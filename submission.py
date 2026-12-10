"""WizardBoxing entry. Read one passage or a stream of JSON lines on stdin."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

BUNDLED = Path(__file__).resolve().parent / "weights"


@lru_cache(maxsize=1)
def load_model(device="cpu", weights=None):
    from base import Detector

    if weights is None and BUNDLED.is_dir():
        weights = BUNDLED
    return Detector(device=device, weights=weights)


def classify(text, *, device="cpu", weights=None):
    """Return the calibrated Base genre-expert probability and its preset decision."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected nonempty text")
    return load_model(device, weights)(text)["experts"]


def predict(text):
    """Return P(AI prose) for one string using the default CPU model."""
    return classify(text)["probability"]


def run(lines, *, jsonl=False, **options):
    if not jsonl:
        yield classify(lines.read(), **options)
        return
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("id")) not in (int, str):
                raise ValueError("expected a string or integer id")
            yield {"id": row["id"], **classify(row.get("text"), **options)}
        except ValueError as exc:
            raise ValueError(f"line {n}: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", action="store_true", help="read one {id, text} object per line")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    parser.add_argument("--weights", type=Path, help="require the three checkpoint files here, offline")
    try:
        for result in run(sys.stdin, **vars(parser.parse_args())):
            print(json.dumps(result, allow_nan=False), flush=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))
