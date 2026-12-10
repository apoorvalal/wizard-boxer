"""Read the document splits and export available training pairs in Wizard Boxer v2 format."""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize_v1(text):
    """Preserve the original HC3 split. The v2 cleanup changes 50-word eligibility."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\[([^\]]+)\]\(_URL_\d+_\)", r"\1", text)
    text = re.sub(r"_URL_\d+_", "", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def answers(path):
    """The original HC3 sample predates v2's PDF and Unicode cleanup."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            for field in ("human_answers", "chatgpt_answers"):
                for raw in q[field]:
                    t = normalize_v1(raw)
                    if len(t.split()) >= 50:
                        yield t
                        break


def records(hc3=None, extra=()):
    """Attach local passages by their UTF-8 digest, preserving the original split."""
    lookup = {digest(t): t for t in answers(hc3)} if hc3 else {}
    for path in extra:
        with path.open(encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"]
                lookup[digest(text)] = text
    with gzip.open(Path(__file__).with_name("sources.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = r.get("text", lookup.get(r["sha"]))
            if text is not None:
                if digest(text) != r["sha"]:
                    raise ValueError(f"Corrupt passage in {r['doc']}")
                r["text"] = text
            yield r


def export(rows, out):
    """Emit one mirror per accepted variant. Keep siblings in the same document family."""
    train = [r for r in rows if r["split"] == "train" and "text" in r]
    human = {r["doc"]: r["text"] for r in train if not r["ai"]}
    count = 0
    for r in train:
        if "target" not in r or r["doc"] not in human:
            continue
        # Upstream drops repeated (source_id, mode), so each pair needs its own ID.
        pair = r["sha"]
        row = dict(id=pair, source_id=pair, doc=r["doc"], domain=r["domain"],
                   human_text=human[r["doc"]], text=r["text"], model=r["writer"],
                   mode="fresh" if r["task"] in ("answer", "draft") else "edit",
                   soft_label=r["target"])
        print(json.dumps(row, ensure_ascii=False), file=out)
        count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hc3", type=Path, help="English all.jsonl")
    parser.add_argument("--extra", type=Path, action="append", default=[], help="Local JSONL with a text field")
    parser.add_argument("--pairs", type=Path, help="Create a new file of training mirrors")
    args = parser.parse_args()
    rows = list(records(args.hc3, args.extra))
    print("Rows by split", Counter(r["split"] for r in rows))
    print("Available passages", sum("text" in r for r in rows))
    if args.pairs:
        with args.pairs.open("x", encoding="utf-8") as out:
            print("Training pairs", export(rows, out))
