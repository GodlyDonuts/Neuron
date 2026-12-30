"""Single-activation comparison. One dot product, tanh, and interval decoding."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import pixels


@dataclass(frozen=True)
class Instant:
    weight: np.ndarray
    bias: float
    order: str = "2618354097"
    amplitude: float = 4.001
    coefficients = 785

    def __post_init__(self):
        w = np.asarray(self.weight, dtype=np.float32)
        if (
            w.shape != (784,)
            or not np.isfinite(w).all()
            or not np.isfinite(self.bias)
            or not 4 < self.amplitude <= 4.5
            or "".join(sorted(self.order)) != "0123456789"
        ):
            raise ValueError("Invalid one-shot neuron")
        object.__setattr__(self, "weight", w)

    def voltage(self, images):
        x = pixels(images).reshape(-1, 784).astype(np.float64) / 255
        return 4.5 + self.amplitude * np.tanh(x @ self.weight + self.bias)

    def decode(self, values):
        slots = np.floor(np.clip(values, 0, 9) + 0.5).astype(np.intp)
        return np.array(list(self.order), dtype=np.uint8)[slots]

    def predict(self, images):
        return self.decode(self.voltage(images))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weight=self.weight,
            bias=np.float32(self.bias),
            order=self.order,
            amplitude=self.amplitude,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(
                d["weight"], float(d["bias"]), d["order"].item(), float(d["amplitude"])
            )


def fit_instant(images, labels, steps=1500):
    """Fit one projection to ten consecutive intervals, with a fixed ordering."""
    order = Instant.order
    amp = Instant.amplitude
    x = pixels(images).reshape(-1, 784).astype(np.float64) / 255
    a = np.column_stack((x, np.ones(len(x))))
    del x
    gram = a.T @ a
    gram[np.diag_indices(784)] += 10
    pre = np.linalg.inv(gram)
    slots = np.argsort(list(order))[labels]
    target = slots.astype(np.float64) - 4.5
    w = pre @ (a.T @ target)
    if steps < 150:
        raise ValueError("The tanh warmup takes 150 steps")
    for i in range(1, steps + 1):
        value = a @ w
        if i < 60:
            err = value - target
            err[(np.abs(target) == 4.5) & (err * target > 0)] = 0
            width = max(0.5, 3 * 0.956**i)
            grad = err / (1 + (err / width) ** 2)
        else:
            # Introduce the saturating nonlinearity gradually. Optimize a
            # smooth approximation to the hit rate between adjacent cutoffs.
            slope = min(1.0, (i - 59) / 90) * np.arctanh(4 / amp) / 4
            cuts = np.arctanh(np.arange(-4, 5) * (np.tanh(4 * slope) / 4)) / slope
            cuts = np.r_[-np.inf, cuts, np.inf]
            temp = max(0.045, 0.27 * 0.979 ** (i - 60))

            def boundary(at):
                p = 1 / (1 + np.exp(np.clip((at - value) / temp, -50, 50)))
                return p * (1 - p)

            grad = (boundary(cuts[slots + 1]) - boundary(cuts[slots])) * (4 * temp)
        step = a.T @ grad
        step[:-1] += 0.5 * w[:-1]
        w -= 1.45 * (pre @ step)
    w *= slope
    return Instant(w[:-1], float(np.float32(w[-1])))
