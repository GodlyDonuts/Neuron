"""Evaluate a frozen one-neuron model, including early stops and input shifts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..data import load_mnist
from .instant import Instant
from .model import ROOT, ClockNeuron
from .scene import make_scenes, read_scene, scene_voltage, window_views

CHECKPOINTS = ("instant.npz", "reset.n1", "scan.n1", "switch.n1")
RESULTS = ROOT / "results/single/test.json"


def information(cm):
    """Empirical mutual information between true and predicted digit in bits."""
    p = cm / cm.sum()
    independent = np.outer(p.sum(axis=1), p.sum(axis=0))
    valid = p > 0
    return round(float(np.sum(p[valid] * np.log2(p[valid] / independent[valid]))), 6)


def translate(x, dx, dy):
    """Zero-filled shifts. No wrapping or recentering in this stress test."""
    out = np.zeros_like(x)
    out[:, max(dy, 0) : 28 + min(dy, 0), max(dx, 0) : 28 + min(dx, 0)] = x[
        :, max(-dy, 0) : 28 - max(dy, 0), max(-dx, 0) : 28 - max(dx, 0)
    ]
    return out


def shift_results(model, images, labels, distance):
    scores = {}
    for name, x, y in (("left", -1, 0), ("right", 1, 0), ("up", 0, -1), ("down", 0, 1)):
        pred = model.predict(translate(images, x * distance, y * distance))
        scores[name] = int((pred == labels).sum())
    return scores


def scene_results(model, images, labels):
    """A separate, synthetic 90-way task using the same frozen weights."""
    rows = []
    for jitter in (False, True):
        canvas, target = make_scenes(images, stride=8, seed=793, jitter=jitter)
        for full in (False, True):
            h = scene_voltage(model, canvas, full=full)
            digit, where = read_scene(model, h, full=full)
            views = window_views(model, full)
            rows.append(
                dict(
                    canvas=44,
                    stride=8,
                    seed=793,
                    jitter=jitter,
                    views_per_window=views,
                    ticks=9 * views * 20 * model.route.side**2,
                    count=len(images),
                    digit_correct=int((digit == labels).sum()),
                    location_correct=int((where == target).sum()),
                    both_correct=int(((where == target) & (digit == labels)).sum()),
                    predictions_sha256=hashlib.sha256(
                        (10 * where + digit).tobytes()
                    ).hexdigest(),
                    voltage_sha256=hashlib.sha256(
                        h.astype("<i8").tobytes()
                    ).hexdigest(),
                )
            )
    return rows


def report(path, images, labels, *, shifts=True, scenes=True):
    model = (ClockNeuron if path.suffix == ".n1" else Instant).load(path)
    extra = {}
    if isinstance(model, ClockNeuron):
        r = model.route
        curve = []
        revised = np.zeros(len(labels), dtype=bool)
        first = None
        for h in model.checkpoints(images):
            guess = model.decode(h)
            if first is None:
                first = guess
            revised |= guess != first
            curve.append(int((guess == labels).sum()))
        if r.side:
            if scenes:
                extra["scenes"] = scene_results(model, images, labels)
            extra["revisions"] = {
                "changed_at_least_once": int(revised.sum()),
                "wrong_to_right": int(((first != labels) & (guess == labels)).sum()),
                "right_to_wrong": int(((first == labels) & (guess != labels)).sum()),
            }
        extra.update(
            ticks=r.ticks,
            views=r.views,
            max_voltage=int(h.max()),
            voltage_bound=model.bound,
            voltage_sha256=hashlib.sha256(h.astype("<i8").tobytes()).hexdigest(),
            correct_by_view=curve,
            bits_per_weight=1 if model.binary else 8,
        )
    else:
        h = model.voltage(images)
        extra.update(ticks=1, views=1, order=model.order, bits_per_weight=32)
    pred = model.decode(h)
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (labels, pred), 1)
    correct = int(cm.trace())
    if shifts:
        extra["shifts"] = {
            str(d): shift_results(model, images, labels, d) for d in (1, 2)
        }
    return dict(
        name=path.stem,
        file=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        coefficients=model.coefficients,
        count=len(images),
        correct=correct,
        errors=len(images) - correct,
        accuracy=correct / len(images),
        mutual_information_bits=information(cm),
        predictions_sha256=hashlib.sha256(pred.tobytes()).hexdigest(),
        per_digit_recall=(cm.diagonal() / cm.sum(1)).round(6).tolist(),
        confusion_true_by_predicted=cm.tolist(),
        **extra,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=ROOT / "models/single")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--json", type=Path)
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    x, y = load_mnist(args.data, test=True)
    reports = []
    for file in CHECKPOINTS:
        r = report(args.models / file, x, y)
        reports.append(r)
        unit = "tick" if r["ticks"] == 1 else "ticks"
        print(
            f"{r['name']:<10} {r['correct']:>5}/{r['count']}  {r['accuracy']:.2%}  "
            f"{r['ticks']:6,d} {unit:<5}  {r['mutual_information_bits']:.3f} bits",
            flush=True,
        )
    if args.check:
        if reports != json.loads(RESULTS.read_text()):
            raise SystemExit(f"Metrics differ from {RESULTS}")
        print("Verified all model hashes, predictions, clock voltages, and metrics.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
