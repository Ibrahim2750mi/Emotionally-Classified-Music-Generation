"""Fetch the pinned MusiCNN graph from Essentia, with checksum verification."""
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from src.audio.features import WEIGHTS, WEIGHT_HASH

URL = "https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.onnx"


def main():
    dest = Path(WEIGHTS)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != WEIGHT_HASH:
            raise SystemExit("Existing graph has an unexpected checksum; move it aside first.")
        print("Verified existing MusiCNN graph.")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temporary = Path(out.name)
            with urllib.request.urlopen(URL, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    out.write(block)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != WEIGHT_HASH:
            raise ValueError("Downloaded graph checksum does not match")
        os.replace(temporary, dest)
        print("Downloaded and verified MusiCNN graph.")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
