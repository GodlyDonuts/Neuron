"""Fit ten direct MNIST class scores using augmented training images."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_mnist, split_indices
from .model import Histogram, Model


@dataclass(frozen=True)
class Recipe:
    histogram: Histogram | None
    quadratic: bool
    lr: float
    epochs: int
    batch: int = 500
    affine: float = 1.0
    elastic: float = 0.55
    shift: float = 0.45
    angle: float = 0.07
    seed: int = 222
    momentum: float = 0.9
    constant: float = 0.35
    decay: float = 0.0
    min_lr_ratio: float = 0.05


RECIPES = {
    "linear": Recipe(
        None,
        False,
        0.1,
        35,
        affine=0.37,
        elastic=0.185,
        constant=0.3,
        decay=0.0015,
        min_lr_ratio=0.02,
    ),
    "pixels": Recipe(
        None, True, 0.45, 160, batch=750, affine=1.2, elastic=0.75, shift=0.4
    ),
    "compact": Recipe(
        Histogram(cells=4, orient=5, deskew=0.55, power=0.55),
        False,
        0.16,
        40,
        affine=0.85,
        elastic=0.48,
    ),
    "edges": Recipe(Histogram(cells=6, bins=8, orient=6), True, 0.8, 65),
}


class Measurements:
    """Batched image operations. No fitted parameters or labels are used."""

    def __init__(self, recipe, device):
        self.recipe = recipe
        self.device = device
        grid = torch.arange(28, device=device, dtype=torch.float32) - 13.5
        self.yy, self.xx = torch.meshgrid(grid, grid, indexing="ij")
        if recipe.histogram:
            dirs, spatial = recipe.histogram.tables()
            self.dirs = torch.as_tensor(dirs, device=device)
            self.spatial = torch.as_tensor(spatial, device=device)

    def transform(self, x, augment):
        # Compose centering, shear correction and training-only distortions
        # into a single backwards warp to avoid repeated image resampling.
        cfg = self.recipe
        if cfg.histogram is None and not augment:
            return x
        xx, yy = self.xx, self.yy
        n = len(x)
        if cfg.histogram:
            mass = x.sum((1, 2)).clamp(min=1e-6)
            cy = (x * yy).sum((1, 2)) / mass
            cx = (x * xx).sum((1, 2)) / mass
            cov = (x * xx * yy).sum((1, 2)) / mass - cx * cy
            var = (x * yy.square()).sum((1, 2)) / mass - cy.square()
            shear = cfg.histogram.deskew * cov / var.clamp(min=1)
        else:
            cy = cx = shear = x.new_zeros(n)
        u, v = xx, yy
        if augment:
            dx, dy, sx, sy, a, b, r = (
                torch.randn(7, n, 1, 1, device=x.device) * cfg.affine
            )
            r = r * cfg.angle
            u = xx * (1 + sx * 0.077) + yy * (a * 0.075 + r) + dx * cfg.shift
            v = yy * (1 + sy * 0.077) + xx * (b * 0.045 - r) + dy * cfg.shift
            noise = torch.randn(n, 2, 5, 5, device=x.device) * cfg.elastic
            ex, ey = F.interpolate(
                noise, size=(28, 28), mode="bicubic", align_corners=True
            ).unbind(1)
            u, v = u + ex, v + ey
        coords = torch.stack(
            (cx[:, None, None] + u + shear[:, None, None] * v, cy[:, None, None] + v),
            dim=-1,
        )
        return F.grid_sample(x[:, None], coords / 14, align_corners=False)[:, 0]

    def __call__(self, x, augment=False):
        x = self.transform(x, augment)
        spec = self.recipe.histogram
        if spec is None:
            return x.flatten(1) / 10
        p = F.pad(x, (1,) * 4)
        dx = p[:, 1:-1, 2:] - p[:, 1:-1, :-2]
        dy = p[:, 2:, 1:-1] - p[:, :-2, 1:-1]
        norm = (dx.square() + dy.square() + 1e-12).sqrt().view(len(x), 1, -1)
        dots = (self.dirs @ torch.stack((dx, dy), dim=1).flatten(2)).clamp(min=0)
        votes = dots * (dots / norm) ** (spec.orient - 1)
        hist = votes @ self.spatial
        return F.normalize(hist.pow(spec.power).flatten(1))


def logits(x, w):
    if w.ndim == 2:
        return x @ w
    return ((x @ w) * x).sum(2).T


def gradient(x, error):
    """Gradient of summed cross-entropy with respect to each output weight."""
    return (error.T[:, :, None] * x).transpose(1, 2) @ x


def export(w, mean, recipe):
    """Absorb centering, input scaling and the appended constant into the scores."""
    scale = 1.0 if recipe.histogram else 0.1
    offset = F.pad(-mean, (0, 1), value=recipe.constant).double().cpu().numpy()
    w = w.double().cpu().numpy()
    if not recipe.quadratic:
        return Model(w[:-1] * scale, offset @ w, histogram=recipe.histogram)
    bias = offset @ w @ offset
    linear = ((w + w.transpose(0, 2, 1)) @ offset)[:, :-1].T * scale
    i, j = np.triu_indices(len(mean))
    pairs = (w[:, i, j] + w[:, j, i] * (i != j)) * scale**2
    return Model(linear, bias, pairs.T.astype(np.float16), recipe.histogram)


@torch.no_grad()
def fit(images, labels, recipe, device, *, final=False, fold=0):
    torch.manual_seed(recipe.seed)
    tr, val = split_indices(fold)
    if final:
        tr = np.concatenate([tr, val])
    x = torch.tensor(images[tr], dtype=torch.float32, device=device) / 255
    y = torch.tensor(labels[tr], dtype=torch.long, device=device)
    measure = Measurements(recipe, device)
    # A training-only centering constant improves the conditioning of SGD.
    # For the feature experiments we estimate it from a shuffled subset.
    if recipe.histogram is None and not recipe.quadratic:
        mean = x.mean(0).flatten() / 10
    else:
        mean = torch.cat([measure(z) for z in x[:6000].split(1000)]).mean(0)
    d = len(mean) + 1
    w = x.new_zeros((10, d, d) if recipe.quadratic else (d, 10))
    velocity = torch.zeros_like(w)
    start = time.monotonic()
    for epoch in range(recipe.epochs):
        # Nesterov SGD on summed per-example gradients with cosine decay.
        cosine = 0.5 * (1 + math.cos(epoch * math.pi / recipe.epochs))
        rate = recipe.lr * (recipe.min_lr_ratio + (1 - recipe.min_lr_ratio) * cosine)
        for idx in torch.randperm(len(x), device=device).split(recipe.batch):
            z = measure(x[idx], augment=True) - mean
            z = F.pad(z, (0, 1), value=recipe.constant)
            error = logits(z, w).softmax(1)
            error.scatter_add_(1, y[idx, None], -torch.ones_like(error[:, :1]))
            grad = gradient(z, error) if recipe.quadratic else z.T @ error
            if recipe.decay:
                grad.add_(w, alpha=recipe.decay)
            velocity.mul_(recipe.momentum).add_(grad)
            w.add_(grad, alpha=-rate).add_(velocity, alpha=-rate * recipe.momentum)
        if (epoch + 1) % 10 == 0 or epoch + 1 == recipe.epochs:
            if not torch.isfinite(w).all():
                raise RuntimeError("Divergent fit")
            print(
                f"Epoch {epoch + 1}/{recipe.epochs}   {time.monotonic() - start:.1f}s",
                flush=True,
            )
    return export(w, mean, recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=list(RECIPES), nargs="+")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--final",
        action="store_true",
        help="Use all 60,000 training images and skip validation.",
    )
    mode.add_argument(
        "--fold",
        type=int,
        choices=range(10),
        default=0,
        help="Validation fold (default 0).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    images, labels = load_mnist(args.data)
    print(f"PyTorch {torch.__version__} on {args.device}")
    for name in args.models:
        recipe = RECIPES[name]
        print(name, json.dumps(asdict(recipe), sort_keys=True))
        model = fit(
            images, labels, recipe, args.device, final=args.final, fold=args.fold
        )
        path = args.output_dir / (
            name + (".npz" if args.final else f"-fold{args.fold}.npz")
        )
        model.save(path)
        print(f"Saved {path}  {model.coefficients:,} coefficients")
        if not args.final:
            _, idx = split_indices(args.fold)
            scores = Model.load(path).scores(images[idx])
            correct = int((scores.argmax(1) == labels[idx]).sum())
            print(f"Validation {correct}/{len(idx)} ({correct / len(idx):.4%})")


if __name__ == "__main__":
    main()
