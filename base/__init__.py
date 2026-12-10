"""Passage scores from Wizard Boxer v3, its continuation and the Base regressions."""
import gzip
from pathlib import Path

import joblib
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.special import expit
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModel

from large import ROOT as LARGE, genre
from large.sources import normalize_v1
from standalone import predict as wb

ROOT = Path(__file__).parent
REV = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
FROZEN_SHA = "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9"
URL = "https://github.com/apoorvalal/wizard-boxer/releases/download/base-v3/continued.safetensors"
SHA = "294e5f15e9be984b303d64783148d318a6ede6fc4f99bf1b5a13c543b964fe22"
EXTERNAL = dict(recht=.8739058375358582, continued=.9998107867215473,
                pooled=.9934530692728961, experts=.9965593624032149)


def checked(path, digest):
    if wb._sha256(path) != digest:
        raise ValueError(f"Invalid checksum for {path}")
    return path


def upstream(kind, weights=None):
    name, _, digest = wb.VERSION_SPECS["v3"][kind]["weights"]
    path = (weights / name if weights is not None else
            wb.resolve_asset("v3", kind, "weights", wb.DEFAULT_CACHE_DIR))
    return checked(path, digest)


def frozen_checkpoint(weights=None):
    path = (weights / "model.safetensors" if weights is not None else
            Path(hf_hub_download("answerdotai/ModernBERT-base", "model.safetensors", revision=REV)))
    return checked(path, FROZEN_SHA)


def encoder(state, prefix, device):
    net = AutoModel.from_config(AutoConfig.from_pretrained(ROOT), attn_implementation="sdpa")
    net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    return net.to(device).eval()


class Detector:
    """The default returns both Base regressions and Recht from two encoder passes."""

    def __init__(self, device="cpu", model="base", *, weights=None):
        if model not in ("base", "recht", "continued"):
            raise ValueError("Expected base, recht or continued")
        if weights is not None:
            weights = Path(weights)
        self.mode, self.device = model, device
        self.heads = dict(np.load(ROOT / "heads.npz", allow_pickle=False))
        tokenizer = gzip.decompress((LARGE / "tokenizer.json.gz").read_bytes())
        self.tok = Tokenizer.from_buffer(tokenizer)
        self.tok.no_padding()
        self.tok.no_truncation()
        self.short = Tokenizer.from_buffer(tokenizer)
        self.short.no_padding()
        self.short.enable_truncation(max_length=512)
        if model == "continued":
            path = (weights if weights is not None else wb.DEFAULT_CACHE_DIR / "base-v3") / "continued.safetensors"
            if weights is None and not path.exists():
                wb._download_verified(URL, path, SHA)
            checked(path, SHA)
        else:
            path = upstream("neural", weights)
        state = load_file(path)
        self.w = state["head.weight"][0].float().to(device)
        self.b = state["head.bias"][0].float().to(device)
        self.net = encoder(state, "encoder.", device)
        if model == "base":
            self.bow = joblib.load(upstream("bow", weights))
            self.router = dict(np.load(LARGE / "heads.npz", allow_pickle=False))
            self.frozen = encoder(load_file(frozen_checkpoint(weights)), "model.", device)

    @torch.inference_mode()
    def __call__(self, text, *, editlens=False):
        raw = wb.normalize_text(text)
        ids = self.tok.encode(normalize_v1(text)).ids
        if not raw or len(ids) > 8192:
            raise ValueError("Supply a nonempty passage of at most 8,192 tokens")

        def clean(t):
            return wb.normalize_text(t, mask_digits=True, collapse_whitespace=True)

        def mean(net, tokens):
            x = torch.tensor([tokens], device=self.device)
            return net(input_ids=x).last_hidden_state[0].mean(0)

        def result(key, logit, cutoff):
            p = float(expit(logit))
            cut = EXTERNAL[key] if editlens else float(cutoff)
            return dict(probability=p, cutoff=cut, flagged=p >= cut)

        prefix = self.short.encode(clean(raw if editlens else text)).ids
        s = float(mean(self.net, prefix) @ self.w + self.b)
        h = self.heads
        key = "continued" if self.mode == "continued" else "recht"
        bias, scale, cut = h[key]
        out = {key: result(key, s if editlens else bias + scale*s, cut)}
        if self.mode != "base":
            return out

        windows = [raw] if editlens else [w for _, _, w in wb.make_windows(raw)]
        scores = sorted(self.bow.decision_function([clean(w) for w in windows]), reverse=True)
        word = scores[min(1, len(scores)-1)]
        z = mean(self.frozen, ids)
        x = np.r_[1., np.clip([word, s], -16.11809555096, 16.11809555096)/10,
                  (z/z.norm()).cpu().numpy()]
        k, a = genre(raw if editlens else text, self.router)
        out["pooled"] = result("pooled", x @ h["pooled"], h["cutoff"][0])
        out["experts"] = result("experts", x @ h["shared"] + a*(x @ h["dev"][k]), h["cutoff"][1])
        return out
