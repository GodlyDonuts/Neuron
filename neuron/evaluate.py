"""Evaluate saved classifiers on the 10,000 untouched MNIST test digits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import load_mnist
from .model import Model

ROOT = Path(__file__).resolve().parents[1]


def report(path, images, labels):
    model = Model.load(path)
    logits = model.scores(images)
    if not np.isfinite(logits).all():
        raise ValueError(f"Non-finite predictions from {path}")
    predicted = logits.argmax(axis=1)
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (labels, predicted), 1)
    correct = int(cm.trace())
    return {
        "name": path.stem,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "inputs": "gradient histograms" if model.histogram else "pixels",
        "input_count": len(model.weight),
        "output": "quadratic" if model.pairs is not None else "affine",
        "coefficients": model.coefficients,
        "count": len(labels),
        "correct": correct,
        "errors": len(labels) - correct,
        "accuracy": correct / len(labels),
        "per_digit_recall": (np.diag(cm) / cm.sum(axis=1)).tolist(),
        "confusion_true_by_predicted": cm.tolist(),
        "predictions_sha256": hashlib.sha256(
            predicted.astype(np.uint8).tobytes()
        ).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", type=Path, nargs="*", default=sorted((ROOT / "models").glob("*.npz"))
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--json", type=Path, help="Write metrics and confusion matrices."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare all saved weights, predictions and metrics with results/test.json.",
    )
    args = parser.parse_args()
    if not args.models:
        parser.error("No models found")
    images, labels = load_mnist(args.data, test=True)
    results = []
    print(
        f"{'Model':14s} {'Coefficients':>14s} {'Correct':>10s} {'Errors':>9s} {'Accuracy':>10s}"
    )
    for path in args.models:
        r = report(path, images, labels)
        results.append(r)
        print(
            f"{r['name']:14s} {r['coefficients']:14,d} {r['correct']:10,d} {r['errors']:9,d} {r['accuracy']:10.2%}",
            flush=True,
        )
    if args.check:
        expected = json.loads((ROOT / "results/test.json").read_text())
        if sorted(results, key=lambda r: r["name"]) != sorted(
            expected, key=lambda r: r["name"]
        ):
            parser.error(
                "Results differ from results/test.json. Check model files and numerical precision."
            )
        print("All model hashes, predictions and metrics match results/test.json.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
