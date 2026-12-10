"""Two calibrated passage regressions sharing a single ModernBERT-large pass."""
import gzip
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModel

from standalone import predict as wb
from .sources import normalize_v1

ROOT = Path(__file__).parent
ENCODER = "https://github.com/apoorvalal/wizard-boxer/releases/download/large-v1/large.safetensors"
SHA256 = "046bc320dcf1a197b03eeb41a35af44628ef77f670f5013d82718e165372edc7"
HASH = HashingVectorizer(n_features=32768, ngram_range=(1, 2), alternate_sign=False)


def genre(text, h):
    """Return the winning genre and its weight in the mixture."""
    text = re.sub(r"\[(?:MASK|masked)\]", "number", text, flags=re.I)
    counts = HASH.transform([re.sub(r"[\d_]+", " ", text)])
    p = expit((counts @ h["router"])[0] + h["bias"])
    k = p.argmax()
    weight = np.clip((p[k] / p.sum() - .50) / .35, 0, 1)
    if not counts.nnz or (counts @ h["centers"][k])[0] < h["floors"][k]:
        weight = 0.
    return k, weight


def word_score(text, bow):
    windows = wb.make_windows(wb.normalize_text(normalize_v1(text)))
    x = [wb.normalize_text(w, mask_digits=True) for _, _, w in windows]
    logits = sorted(bow.decision_function(x), reverse=True)
    return logits[min(1, len(logits) - 1)]


class Detector:
    def __init__(self, device="cpu"):
        path = wb.DEFAULT_CACHE_DIR / "large-v1" / "large.safetensors"
        if not path.exists():
            wb._download_verified(ENCODER, path, SHA256)
        elif wb._sha256(path) != SHA256:
            raise ValueError(f"Invalid encoder checksum. Remove {path} and retry.")
        lexical = wb.resolve_asset("v2", "bow", "weights", wb.DEFAULT_CACHE_DIR)
        if wb._sha256(lexical) != wb.VERSION_SPECS["v2"]["bow"]["weights"][2]:
            raise ValueError("Invalid Wizard Boxer v2 word weights")
        self.bow = joblib.load(lexical)
        self.tokenizer = Tokenizer.from_buffer(gzip.decompress((ROOT / "tokenizer.json.gz").read_bytes()))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512)
        self.device = device
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(ROOT), attn_implementation="sdpa")
        state = load_file(path)
        self.w = state.pop("head.weight")[0].to(device)
        self.b = state.pop("head.bias")[0].to(device)
        self.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()})
        self.encoder.to(device).eval()
        with np.load(ROOT / "heads.npz", allow_pickle=False) as heads:
            self.h = dict(heads)

    @torch.inference_mode()
    def __call__(self, text):
        clean = wb.normalize_text(text, mask_digits=True)
        if not clean:
            raise ValueError("Empty passage")
        ids = torch.tensor([self.tokenizer.encode(clean).ids], device=self.device)
        mean = self.encoder(input_ids=ids).last_hidden_state[0].mean(0)
        neural = (mean @ self.w + self.b).item()
        z = (mean / mean.norm()).cpu().numpy()
        scores = np.clip([word_score(text, self.bow), neural], -16.11809555096, 16.11809555096)
        x = np.r_[1., scores / 10., z]
        h = self.h
        k, a = genre(text, h)
        logits = [x @ h["pooled"], x @ h["shared"] + a * (x @ h["dev"][k])]
        return {name: dict(probability=float(p), cutoff=float(c), flagged=bool(p >= c))
                for name, p, c in zip(("pooled", "experts"), expit(logits), h["cutoff"])}
