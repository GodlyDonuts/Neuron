"""NumPy inference. The only fitted function is a set of ten class scores."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Histogram:
    """Fixed image measurements, shared by all ten classes."""

    cells: int = 7
    bins: int = 8
    orient: int = 3
    deskew: float = 0.7
    power: float = 0.65
    extent: float = 23.0

    @property
    def size(self):
        return self.cells**2 * self.bins

    def tables(self):
        # One tent centered on each cell in each dimension. The product of
        # the two tents is the bilinear vote of a pixel into a grid cell.
        grid = np.arange(28, dtype=np.float32) - 13.5
        step = self.extent / self.cells
        centers = (
            np.arange(self.cells, dtype=np.float32) - (self.cells - 1) / 2
        ) * step
        w = np.maximum(0, 1 - np.abs(centers[:, None] - grid) / step)
        angle = np.arange(self.bins) * (2 * np.pi / self.bins)
        directions = np.column_stack((np.cos(angle), np.sin(angle))).astype(np.float32)
        return directions, np.kron(w, w).T.copy()


def deskew(images, amount):
    """Center the ink and remove a fraction of the horizontal shear."""
    grid = np.arange(28, dtype=np.float32) - 13.5
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    mass = np.maximum(images.sum((1, 2)), 1e-6)
    cx = (images * xx).sum((1, 2)) / mass
    cy = (images * yy).sum((1, 2)) / mass
    cov = (images * xx * yy).sum((1, 2)) / mass - cx * cy
    var = (images * yy**2).sum((1, 2)) / mass - cy**2
    shear = amount * cov / np.maximum(var, 1)
    x = xx + 13.5 + cx[:, None, None] + shear[:, None, None] * yy
    y = yy + 13.5 + cy[:, None, None]
    # A one-pixel zero border also handles samples further outside the image.
    pad = np.pad(images, ((0, 0), (1, 1), (1, 1)))
    x = np.clip(x + 1, 0, 29)
    y = np.clip(y + 1, 0, 29)
    x0 = np.minimum(x, 28).astype(np.intp)
    y0 = np.minimum(y, 28).astype(np.intp)
    fx = x - x0.astype(np.float32)
    fy = y - y0.astype(np.float32)
    k = np.arange(len(images))[:, None, None]
    lo = (1 - fx) * pad[k, y0, x0] + fx * pad[k, y0, x0 + 1]
    hi = (1 - fx) * pad[k, y0 + 1, x0] + fx * pad[k, y0 + 1, x0 + 1]
    return (1 - fy) * lo + fy * hi


def gradients(images, spec: Histogram, tables):
    """Signed edge histograms using central differences and soft votes."""
    a = np.pad(deskew(images, spec.deskew), ((0, 0), (1, 1), (1, 1)))
    dx = a[:, 1:-1, 2:] - a[:, 1:-1, :-2]
    dy = a[:, 2:, 1:-1] - a[:, :-2, 1:-1]
    norm = np.sqrt(dx * dx + dy * dy + 1e-12).reshape(len(images), 1, 784)
    dirs, spatial = tables
    dots = dirs @ np.stack((dx, dy), axis=1).reshape(len(images), 2, 784)
    np.maximum(dots, 0, out=dots)
    # A gradient of angle a and magnitude m votes m max(cos(a-bin), 0)^orient.
    dots *= (dots / norm) ** (spec.orient - 1)
    hist = (dots.reshape(-1, 784) @ spatial).reshape(len(images), -1) ** spec.power
    return hist / np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-12)


class Model:
    """Ten affine or quadratic scores on pixels or fixed measurements.

    Pass uint8 images with shape (N,28,28) or (28,28). For floats, use [0,1].
    """

    def __init__(self, weight, bias, pairs=None, histogram: Histogram | None = None):
        self.histogram = histogram
        self.tables = histogram.tables() if histogram else None
        d = histogram.size if histogram else 784
        self.weight = np.asarray(weight, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        if self.weight.shape != (d, 10) or self.bias.shape != (10,):
            raise ValueError("Expected one column and one bias per digit")
        self.pairs = None
        if pairs is not None:
            if pairs.shape != (d * (d + 1) // 2, 10):
                raise ValueError(
                    "Expected one coefficient per unordered pair per digit"
                )
            # Expand once so that BLAS can contract Q without materializing
            # all pair products for every example. The lower triangle is zero.
            self.pairs = np.zeros((10, d, d), dtype=np.float32)
            i, j = np.triu_indices(d)
            self.pairs[:, i, j] = pairs.T

    @property
    def coefficients(self):
        d = self.weight.shape[0]
        return 10 * (d + 1 + (0 if self.pairs is None else d * (d + 1) // 2))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            spec = (
                Histogram(**json.loads(data["histogram"].item()))
                if "histogram" in data
                else None
            )
            return cls(data["weight"], data["bias"], data.get("pairs"), spec)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Store the compact affine histogram head in half precision. For
        # polynomial scores keep linear and bias terms in single precision.
        dtype = np.float16 if self.histogram and self.pairs is None else np.float32
        fields = dict(weight=self.weight.astype(dtype), bias=self.bias.astype(dtype))
        if self.histogram:
            fields["histogram"] = json.dumps(asdict(self.histogram), sort_keys=True)
        if self.pairs is not None:
            i, j = np.triu_indices(self.weight.shape[0])
            fields["pairs"] = self.pairs[:, i, j].T.astype(np.float16)
        np.savez_compressed(path, **fields)

    def _scores(self, images):
        if self.histogram:
            x = gradients(images, self.histogram, self.tables)
        else:
            x = images.reshape(-1, 784)
        scores = x @ self.weight + self.bias
        if self.pairs is not None:
            for c, q in enumerate(self.pairs):
                scores[:, c] += np.einsum("ij,ij->i", x @ q, x)
        return scores

    def scores(self, images, *, batch_size=256):
        x = np.asarray(images)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3 or x.shape[1:] != (28, 28) or len(x) == 0:
            raise ValueError("Expected a non-empty batch of 28x28 digits")
        if x.dtype == np.uint8:
            x = x.astype(np.float32) / 255
        elif (
            x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("Use uint8 in [0,255] or floats in [0,1]")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return np.concatenate(
            [
                self._scores(x[i : i + batch_size].astype(np.float32, copy=False))
                for i in range(0, len(x), batch_size)
            ]
        )

    def predict(self, images):
        return self.scores(images).argmax(axis=1)
