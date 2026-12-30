"""Integer recurrence for a clocked scan over a masked set of views."""

from itertools import product
from pathlib import Path

import numpy as np

from ..single.model import ROOT, pixels
from ..single.routes import Routing

MODELS = ROOT / "models/packed"
DEFAULT_MODEL = MODELS / "scan_4b_50v.ns"
RESULTS = ROOT / "results/packed/test.json"
ROUTE = Routing(dx=1, dy=1, sx=3, sy=1, divisor=5, side=3)


def routes():
    return np.concatenate(list(ROUTE.frames()))


def pool(a):
    """Sum over 3x3 neighborhoods with the scan's wraparound convention."""
    return sum(
        np.roll(a, (i, j), axis=(1, 2)) for i, j in product([-1, 0, 1], repeat=2)
    )


def route_weights(w, addresses):
    m = np.empty(addresses.shape, np.float32)
    m[np.arange(len(m))[:, None], addresses] = w
    return m


def pack(w, bits, chosen):
    mask = np.zeros(192, dtype=np.uint8)
    mask[list(chosen)] = 1
    values = ((w[:, None] >> np.arange(bits)) & 1).astype("u1")
    return (
        b"NS1"
        + bytes([bits])
        + np.packbits(mask, bitorder="little").tobytes()
        + np.packbits(values, bitorder="little").tobytes()
    )


def unpack(blob):
    if len(blob) < 4 or blob[:3] != b"NS1":
        raise ValueError("Invalid NS1 header")
    bits = blob[3]
    if bits not in (2, 3, 4) or len(blob) != 28 + 98 * bits:
        raise ValueError("Bad precision or checkpoint length")
    arr = np.unpackbits(np.frombuffer(blob[4:], "u1"), bitorder="little")
    if np.any(arr[189:192]) or not arr[:189].any():
        raise ValueError("Invalid view mask")
    w = arr[192:].reshape(784, bits) @ (1 << np.arange(bits))
    return w, np.flatnonzero(arr[:189])


class PackedNeuron:
    """Compile the fixed wiring once. Only h recurs between updates."""

    def __init__(self, blob):
        w, ids = unpack(blob)
        self.bits = blob[3]
        self.views = len(ids)
        self.count = 10 * self.views
        addresses = routes().reshape(189, 10, 784)[ids].reshape(-1, 784)
        self.weights = route_weights(w, addresses).astype(np.int32)
        forms = pool(self.weights.reshape(-1, 28, 28)).reshape(-1, 784)
        # Double precision exactly represents these integer dot products.
        self.delta = (forms[:-1] - forms[1:]).astype(np.float64)
        # All rows have the same mass. See docs/packed.md for the worst-case proof.
        deviation = np.abs(784 * forms - forms[0].sum()).sum(1).max()
        self.bound = int(255 * self.count * deviation // 784 + self.count - 1)

    @classmethod
    def load(cls, path=DEFAULT_MODEL):
        return cls(Path(path).read_bytes())

    def predict(self, images, *, check=False):
        """Accept raw MNIST bytes or normalized floats, one digit or a batch."""
        raw = pixels(images)
        result = []
        for start in range(0, len(raw), 512):
            x = raw[start : start + 512].reshape(-1, 784).astype(np.float64)
            drives = (self.delta @ x.T).astype(np.int64)
            h = np.zeros(len(x), np.int64)
            for delta in drives:
                h = np.maximum(0, h + self.count * delta + 1)
                if check and h.max() > self.bound:
                    raise AssertionError("State bound exceeded")
            pred = (h % 10).astype("u1")
            if check:
                # Independent maximum, pooling images instead of weights.
                pooled = pool(x.reshape(-1, 28, 28)).reshape(-1, 784)
                reference = 9 - (pooled @ self.weights.T).argmax(1) % 10
                np.testing.assert_array_equal(pred, reference)
            result.append(pred)
        return np.concatenate(result)
