"""Replay packed models and check the saved hashes and counts."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..data import load_mnist
from ..single.model import ROOT
from .model import MODELS, RESULTS, PackedNeuron


def report(path, images, labels, runner=None):
    blob = path.read_bytes()
    model = PackedNeuron(blob)
    pred = model.predict(images, check=True)
    if runner is not None:
        raw = subprocess.check_output([runner, path], input=images.tobytes())
        np.testing.assert_array_equal(np.frombuffer(raw, "u1"), pred)
    return {
        "bytes": len(blob),
        "views": model.views,
        "updates": model.count - 1,
        "max_state_bound": model.bound,
        "unsigned_bits": model.bound.bit_length(),
        "correct": int((pred == labels).sum()),
        "count": len(labels),
        "model_sha256": hashlib.sha256(blob).hexdigest(),
        "predictions_sha256": hashlib.sha256(pred.tobytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=MODELS)
    p.add_argument("--check", action="store_true", help="Verify the published report.")
    p.add_argument(
        "--c", action="store_true", help="Compare every prediction with C99."
    )
    p.add_argument("--json", type=Path, help="Write the complete report.")
    args = p.parse_args()
    files = sorted(args.models.glob("*.ns"))
    if not files:
        p.error("No packed models found")
    x, y = load_mnist(args.data, test=True)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        runner = None
        if args.c:
            runner = Path(tmp) / "replay"
            subprocess.run(
                ["cc", "-std=c99", "-O3", ROOT / "scripts/packed.c", "-o", runner],
                check=True,
            )
        for path in files:
            r = report(path, x, y, runner)
            results[path.name] = r
            print(
                f"{path.name:18} {r['bytes']} bytes  {r['updates']:4} updates  {r['correct']}/{len(y)}  {r['correct'] / len(y):.2%}",
                flush=True,
            )
    if args.check:
        if results != json.loads(RESULTS.read_text()):
            p.error("Mismatch with results/packed/test.json")
        print("All checkpoint hashes, prediction hashes and metrics match.")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
