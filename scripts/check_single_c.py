"""Compile the C reference and replay every clock tick on all 10,000 test images."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"))
    args = parser.parse_args()
    data = gzip.decompress((ROOT / "data/t10k-images-idx3-ubyte.gz").read_bytes())
    if (
        struct.unpack(">4I", data[:16]) != (2051, 10000, 28, 28)
        or len(data) != 16 + 7840000
    ):
        raise ValueError("Expected the MNIST test images")
    records = json.loads((ROOT / "results/single/test.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "neuron-c"
        subprocess.run(
            [
                args.cc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-O3",
                ROOT / "scripts/neuron.c",
                "-o",
                exe,
            ],
            check=True,
        )
        for r in records:
            if not r["file"].endswith(".n1"):
                continue
            path = ROOT / "models/single" / r["file"]
            out = subprocess.run(
                [exe, path], input=data[16:], stdout=subprocess.PIPE, check=True
            )
            predictions = bytearray()
            voltages = hashlib.sha256()
            for row in out.stdout.splitlines():
                digit, h = map(int, row.split())
                predictions.append(digit)
                voltages.update(struct.pack("<q", h))
            if (
                len(predictions) != r["count"]
                or hashlib.sha256(predictions).hexdigest() != r["predictions_sha256"]
                or voltages.hexdigest() != r["voltage_sha256"]
            ):
                raise ValueError(f"C replay mismatch for {path}")
            print(f"{r['name']} passed on {len(predictions)} images", flush=True)


if __name__ == "__main__":
    main()
