"""Score one passage from stdin with both regressions."""
import argparse
import json
import sys

from . import Detector

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda or xpu")
args = parser.parse_args()
print(json.dumps(Detector(args.device)(sys.stdin.read()), indent=2))
