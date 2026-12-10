"""Score one passage from standard input."""
import argparse
import json
import sys

from . import Detector

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="cpu")
parser.add_argument("--model", choices=["base", "recht", "continued"], default="base")
parser.add_argument("--editlens", action="store_true", help="Use Wizard Boxer's document protocol and 0.1% target")
args = parser.parse_args()
score = Detector(args.device, args.model)
print(json.dumps(score(sys.stdin.read(), editlens=args.editlens), indent=2))
