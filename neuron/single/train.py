"""Fit the one-neuron models on a training fold or all 60,000 training images."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..data import load_mnist, split_indices
from .instant import Instant, fit_instant
from .model import ClockNeuron
from .routes import Routing

SCAN = Routing(a=20, b=11, dx=1, dy=1, sx=3, sy=1, divisor=5, side=3)
NAMES = ("instant", "reset", "scan", "switch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=NAMES)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/single"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument(
        "--batch", type=int, help="Limit training rows per device block."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fold", type=int, choices=range(10), default=0)
    group.add_argument(
        "--final", action="store_true", help="Fit on all training images."
    )
    args = parser.parse_args()
    images, labels = load_mnist(args.data)
    if args.final:
        out = args.out / "final"
    else:
        out = args.out / f"fold{args.fold}"
        train, val = split_indices(args.fold)
        vx, vy = images[val], labels[val]
        images, labels = images[train], labels[train]
    if set(args.models) - {"instant"}:
        import torch
        from .fit import fit_reset, fit_scan, fit_switch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Fitting on {device} with PyTorch {torch.__version__}", flush=True)
    scan = None
    for name in NAMES:
        if name not in args.models:
            continue
        print(f"Training {name} on {len(images)} images", flush=True)
        if name == "instant":
            model = fit_instant(images, labels)
        elif name == "reset":
            model = fit_reset(images, labels, device=device)
        else:
            if scan is None:
                scan = fit_scan(images, labels, SCAN, device=device, batch=args.batch)
            model = (
                scan
                if name == "scan"
                else fit_switch(images, labels, scan, device=device, batch=args.batch)
            )
        path = out / (name + (".npz" if name == "instant" else ".n1"))
        model.save(path)
        saved = (Instant if name == "instant" else ClockNeuron).load(path)
        print(f"{path} ({path.stat().st_size} bytes)", flush=True)
        if not args.final:
            n = int((saved.predict(vx) == vy).sum())
            print(f"Fold {args.fold}  {n}/{len(vy)}  {n / len(vy):.2%}", flush=True)


if __name__ == "__main__":
    main()
