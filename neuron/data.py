"""Read the canonical MNIST IDX files. Download only the requested split."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import urllib.request

import numpy as np

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
SHA256 = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
SPLIT_SEED = 314159
VAL_SIZE = 6000


def _read(path: Path) -> bytes:
    if path.is_file():
        compressed = path.read_bytes()
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(URL + path.name, timeout=60) as response:
            compressed = response.read()
    if hashlib.sha256(compressed).hexdigest() != SHA256[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path}. Remove the file and retry.")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(compressed)
        os.replace(tmp.name, path)
    return gzip.decompress(compressed)


def load_mnist(root: str | Path = "data", *, test: bool = False):
    prefix, count = ("t10k", 10000) if test else ("train", 60000)
    images = _read(Path(root) / f"{prefix}-images-idx3-ubyte.gz")
    labels = _read(Path(root) / f"{prefix}-labels-idx1-ubyte.gz")
    if struct.unpack(">4I", images[:16]) != (2051, count, 28, 28):
        raise ValueError("Invalid MNIST image header")
    if struct.unpack(">2I", labels[:8]) != (2049, count):
        raise ValueError("Invalid MNIST label header")
    return (
        np.frombuffer(images, dtype=np.uint8, offset=16).reshape(count, 28, 28),
        np.frombuffer(labels, dtype=np.uint8, offset=8).reshape(count),
    )


def split_indices(fold: int = 0):
    """Reserve one of ten disjoint 6,000-example validation folds."""
    if not 0 <= fold < 10:
        raise ValueError("Fold must be between 0 and 9")
    idx = np.random.default_rng(SPLIT_SEED).permutation(60000)
    idx = np.roll(idx, -fold * VAL_SIZE)
    return idx[VAL_SIZE:], idx[:VAL_SIZE]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--test", action="store_true", help="Also fetch the official test split."
    )
    args = parser.parse_args()
    print("Training images:", load_mnist(args.data)[0].shape)
    if args.test:
        print("Test images:", load_mnist(args.data, test=True)[0].shape)
