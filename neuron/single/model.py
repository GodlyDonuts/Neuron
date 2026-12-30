"""One shared vector, one recurrent ReLU, one integer of state per image."""

from __future__ import annotations

from collections import deque
from dataclasses import astuple, dataclass
from itertools import islice
from pathlib import Path
import struct

import numpy as np

from .routes import Routing

ROOT = Path(__file__).resolve().parents[2]
HEADER = struct.Struct("<4s8Bi")
MAGIC = b"N1v1"
PACKED = b"N1b1"


def pixels(images):
    """Accept MNIST bytes or normalized floating-point images."""
    x = np.asarray(images)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (28, 28) or not len(x):
        raise ValueError("Expected a 28x28 image or a non-empty batch")
    if x.dtype == np.uint8:
        return x
    if x.dtype.kind != "f" or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Use uint8 in [0, 255] or floats in [0, 1]")
    return np.rint(x.astype(np.float64) * 255).astype(np.uint8)


@dataclass(frozen=True)
class ClockNeuron:
    """The sign and addresses of each stimulus depend only on the clock."""

    weight: np.ndarray
    route: Routing
    bias: int = 0

    def __post_init__(self):
        dtype = np.uint8 if self.route.side else np.int8
        w = np.asarray(self.weight)
        if w.shape != (784,) or w.dtype != dtype:
            raise ValueError(f"Expected 784 {np.dtype(dtype)} weights")
        if type(self.bias) is not int or not -(2**31) <= self.bias < 2**31:
            raise ValueError("Bias must be a signed 32-bit integer")
        if self.route.side and self.bias:
            raise ValueError("The scanning neuron has no learned bias")
        w = w.copy()
        w.setflags(write=False)
        object.__setattr__(self, "weight", w)

    @property
    def bound(self):
        """Worst-case safe bound for the voltage, including clock increments."""
        r = self.route
        magnitude = 255 * int(np.abs(self.weight.astype(np.int64)).sum())
        if r.side:
            return r.gain * (r.side**2 * (1 + magnitude) + 1) - 1
        return r.ticks * (r.gain * (magnitude + abs(self.bias)) + 1)

    @property
    def coefficients(self):
        return 784 if self.route.side else 785

    @property
    def binary(self):
        return bool(self.route.side and self.weight.max() <= 1)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        magic, weights = MAGIC, self.weight
        if self.binary:
            magic, weights = PACKED, np.packbits(weights, bitorder="little")
        path.write_bytes(
            HEADER.pack(magic, *astuple(self.route), self.bias) + weights.tobytes()
        )

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        if (raw[:4], len(raw)) not in {
            (MAGIC, HEADER.size + 784),
            (PACKED, HEADER.size + 98),
        }:
            raise ValueError("Expected an N1v1 or N1b1 model")
        _, *config, bias = HEADER.unpack_from(raw)
        route = Routing(*config)
        w = np.frombuffer(
            raw, dtype=np.uint8 if route.side else np.int8, offset=HEADER.size
        )
        if raw.startswith(PACKED):
            if not route.side:
                raise ValueError("Packed weights require a scanning schedule")
            w = np.unpackbits(w, bitorder="little")
        return cls(w, route, bias)

    def trace(self, image, *, views=None, start=0):
        """Literal single-cell implementation. Yield signed current and voltage.

        The caller may record the trace for display. No history is read back.
        """
        x = pixels(image)
        if len(x) != 1:
            raise ValueError("Trace one image at a time")
        x = x.ravel().astype(np.int64)
        w = self.weight.astype(np.int64)
        h = int(start)
        offset = 1 if self.route.side else self.bias
        for sign, addresses in self.route.pulses(views):
            current = sign * (offset + int(w @ x[addresses]))
            h = max(0, h + self.route.gain * current + 1)
            yield current, h

    def decode(self, voltage):
        width = 2 * self.route.side**2 if self.route.side else 1
        return (np.asarray(voltage, dtype=np.int64) // width % 10).astype(np.uint8)

    def checkpoints(self, images, *, views=None, start=0):
        """Batch the arithmetic, retaining the same single recurrent state.

        Within a negative sweep each update decreases until it clips. Within
        a positive sweep it always increases. This allows exact fusion of a
        sweep. The dot products are small integers in binary64, and voltage
        arithmetic is int64. Use trace() to run every physical tick separately.
        """
        r = self.route
        x = pixels(images).astype(np.float64)
        if r.side > 1:
            x = sum(np.roll(x, (-dy, -dx), axis=(1, 2)) for dx, dy in r.offsets())
        x = x.reshape(-1, 784)
        h = np.broadcast_to(np.asarray(start, dtype=np.int64), (len(x),))
        frames = r.frames(views)
        m = r.side**2
        while block := list(islice(frames, 8)):
            # Move each fixed permutation to the weight side of the dot
            # product. The only parameters are the original 784 weights.
            indices = np.concatenate(block)
            kernel = np.empty(indices.shape, dtype=np.float64)
            np.put_along_axis(kernel, indices, self.weight[None, :], axis=1)
            for j, q in enumerate((kernel @ x.T).astype(np.int64), 1):
                if m:
                    charge = r.gain * (m + q)
                    h = np.maximum(0, h - charge + m)
                    h += charge + m
                    if j % 10 == 0:
                        yield h
                else:
                    h = np.maximum(0, h + 10 * (self.bias + q) + 1)
        if not m:
            yield h

    def voltage(self, images, *, views=None, start=0):
        """Keep only the final voltage, regardless of the number of views."""
        return deque(self.checkpoints(images, views=views, start=start), maxlen=1).pop()

    def predict(self, images, *, views=None):
        return self.decode(self.voltage(images, views=views))
