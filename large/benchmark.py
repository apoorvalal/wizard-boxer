"""Evaluate the two Large heads with the upstream v3 document protocol."""
import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.special import expit

from data_utils import calibrate_thresholds, load_jsonl, normalize_text
from . import Detector, genre


@torch.inference_mode()
def score(model, texts, batch_size):
    """One lexical score per document and a 512-token neural prefix, as in 06_evaluate."""

    clean = [normalize_text(t, mask_digits=True, collapse_whitespace=True) for t in texts]
    order = sorted(range(len(clean)), key=lambda i: len(clean[i]))
    out = np.empty((len(texts), 2))
    h = model.h
    model.tokenizer.enable_padding(pad_id=model.encoder.config.pad_token_id)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        batch = [clean[j] for j in idx]
        enc = model.tokenizer.encode_batch(batch)
        ids = torch.tensor([e.ids for e in enc], device=model.device)
        mask = torch.tensor([e.attention_mask for e in enc], device=model.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=model.device == "cuda"):
            hidden = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        mean = (hidden.float() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        neural = (mean @ model.w.float() + model.b.float()).cpu().numpy()
        z = torch.nn.functional.normalize(mean).cpu().numpy()
        word = model.bow.decision_function(batch)
        scores = np.clip(np.c_[word, neural], -16.11809555096, 16.11809555096)
        x = np.column_stack([np.ones(len(idx)), scores / 10, z])
        k, a = zip(*(genre(texts[j], h) for j in idx))
        adjustment = a * np.sum(x * h["dev"][list(k)], axis=1)
        out[idx] = expit(np.c_[x @ h["pooled"], x @ h["shared"] + adjustment])
    return out.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", type=Path, help="Output of 01_build_pool.py")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()

    evaluate = import_module("06_evaluate")
    editlens = import_module("07_eval_editlens")
    model = Detector(args.device)
    reports = {"pooled": {}, "experts": {}}
    with (args.splits / "dev.jsonl").open() as f:
        dev = [json.loads(line)["text"] for line in f if line.strip()]
    assert len(dev) == 19477
    for report, scores in zip(reports.values(), score(model, dev, 32)):
        report["thresholds"] = calibrate_thresholds(scores)
    for name, size in (("golden", 105322), ("ood", 15000)):
        rows = load_jsonl(args.splits / f"{name}.jsonl")
        assert len(rows) == size
        for report, scores in zip(reports.values(), score(model, [r["text"] for r in rows], 32)):
            report[name] = evaluate.eval_human_split(rows, scores, report["thresholds"])
    for name in editlens.SPLITS:
        rows = list(load_dataset("pangram/editlens_iclr", split=name, streaming=True,
                                 revision="718b6da7ded8a5ce98a3a69928a55af7c336daf4"))
        texts = [normalize_text(r["text"]) for r in rows]
        for report, scores in zip(reports.values(), score(model, texts, 64)):
            report[name] = editlens.summarize_split(rows, scores, report["thresholds"])
            if name == "test":
                labels = np.array([r["text_type"] for r in rows])
                fifth = np.sort(scores[labels == "human_written"])[-5]
                detected = (scores > fifth) & (labels == "ai_generated")
                report["max_detections_at_four_fp"] = int(detected.sum())
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
