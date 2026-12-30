"""Re-evaluate three saved training folds without opening the official test set."""

import argparse
import csv
from pathlib import Path

from ..data import load_mnist, split_indices
from .evaluate import CHECKPOINTS, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("runs/single"))
    p.add_argument("--csv", type=Path, default=Path("runs/single/validation.csv"))
    args = p.parse_args()
    images, labels = load_mnist(args.data)
    rows = []
    for name in CHECKPOINTS:
        correct = 0
        for fold in range(3):
            _, v = split_indices(fold)
            result = report(
                args.models / f"fold{fold}" / name,
                images[v],
                labels[v],
                shifts=False,
                scenes=False,
            )
            correct += result["correct"]
            row = {
                key: result[key]
                for key in (
                    "name",
                    "count",
                    "correct",
                    "ticks",
                    "bytes",
                    "mutual_information_bits",
                )
            }
            row.update(fold=fold, min_recall=min(result["per_digit_recall"]))
            curve = result.get("correct_by_view", [])
            for k in [1, 7, 21, 63, 189]:
                row[f"correct_at_view_{k}"] = (
                    curve[k - 1] if len(curve) >= k and len(curve) > 1 else ""
                )
            row.update(
                sha256=result["sha256"], predictions_sha256=result["predictions_sha256"]
            )
            rows.append(row)
        print(f"{name:<12} {correct}/18000  {correct / 18000:.3%}")
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
