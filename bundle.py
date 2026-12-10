"""Build the WizardBoxing inference archive from the checkout and verified checkpoints."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from base import frozen_checkpoint, upstream

ROOT = Path(__file__).resolve().parent
FILES = """
README.md LICENSE NOTICE requirements.txt submission.py test_submission.py
examples/passages.jsonl standalone/predict.py
base/__init__.py base/config.json base/heads.npz
large/__init__.py large/heads.npz large/sources.py large/tokenizer.json.gz large/Apache-2.0
""".split()


def build(destination):
    """Exclude training texts, caches, credentials and comparison checkpoints."""
    files = {name: ROOT / name for name in FILES}
    for path in (upstream("neural"), upstream("bow"), frozen_checkpoint()):
        # The Hugging Face cache may use a symlink to a content-addressed blob.
        files["weights/" + path.name] = path
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "entry.zip"
        with ZipFile(archive, "w") as out:
            checks = []
            for name, path in sorted(files.items()):
                digest = hashlib.sha256()
                with path.open("rb") as src, out.open(ZipInfo(name), "w") as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                        digest.update(block)
                checks.append(f"{digest.hexdigest()}  {name}\n")
            out.writestr(ZipInfo("SHA256SUMS"), "".join(checks))
        archive.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "dist/WizardBoxing.zip")
    args = parser.parse_args()
    build(args.output)
    print(args.output)
