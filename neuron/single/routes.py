"""Data-independent wiring. Every address map is a permutation of 784 inputs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


def _center_first(radius):
    return sorted(range(-radius, radius + 1), key=abs)


@dataclass(frozen=True)
class Routing:
    """Two modular shears generate the wiring at successive clock phases.

    side=0 means nine direct updates. Otherwise, walk a square of side**2
    raw-pixel offsets in each direction for each of the ten phases of a view.
    """

    a: int = 20
    b: int = 11
    dx: int = 0
    dy: int = 0
    sx: int = 0
    sy: int = 0
    divisor: int = 1
    side: int = 0

    def __post_init__(self):
        fields = (
            self.a,
            self.b,
            self.dx,
            self.dy,
            self.sx,
            self.sy,
            self.divisor,
            self.side,
        )
        if any(type(n) is not int or not 0 <= n <= 255 for n in fields):
            raise ValueError("Routing constants must be unsigned bytes")
        if self.a >= 28 or self.b >= 28 or not self.divisor:
            raise ValueError("Bad shear or divisor")
        if self.side > 5 or self.views > 1000 or (not self.side and self.views != 1):
            raise ValueError("Unsupported scan size")

    @property
    def views(self):
        return (
            (2 * self.dx + 1)
            * (2 * self.dy + 1)
            * (2 * self.sx + 1)
            * (2 * self.sy + 1)
        )

    @property
    def ticks(self):
        return 20 * self.side**2 * self.views if self.side else 9

    @property
    def gain(self):
        # Leave enough room for the age even across nine consecutive windows.
        return 9 * self.ticks if self.side else 10

    def poses(self):
        """Read the center first. Shorter runs are prefixes of the same scan."""
        # Slant changes fastest. Follow with tilt, then horizontal and vertical shift.
        for dy, dx, sy, sx in product(
            *map(_center_first, (self.dy, self.dx, self.sy, self.sx))
        ):
            yield dx, dy, sx, sy

    def offsets(self):
        # Even-sized squares use the two central coordinates 0 and 1.
        r = range(1 + self.side // 2 - self.side, 1 + self.side // 2)
        return tuple(product(r, repeat=2))

    def phases(self):
        """Row j gives the pixel addresses for the j-th use of the weight vector."""
        i = np.arange(784, dtype=np.int32)
        x, y = i % 28, i // 28
        u = (x + self.a * y) % 28
        v = (y + self.b * u) % 28
        step = 28 * v + u
        rows = [i]
        for _ in range(9 if self.side else 8):
            rows.append(step[rows[-1]])
        return np.stack(rows)

    def frames(self, views=None):
        """Generate a view at a time. Coordinates wrap at the image boundary."""
        if views is None:
            views = self.views
        if type(views) is not int or not 1 <= views <= self.views:
            raise ValueError(f"Choose an integer between 1 and {self.views} views")
        phase = self.phases()
        if not self.side:
            yield phase
            return
        x, y = phase % 28, phase // 28
        d = self.divisor
        for i, (dx, dy, sx, sy) in enumerate(self.poses()):
            if i == views:
                return
            u = (x + dx + ((y - 14) * sx + d // 2) // d) % 28
            v = (y + dy + ((u - 14) * sy + d // 2) // d) % 28
            yield v * 28 + u

    def pulses(self, views=None):
        """Yield (polarity, address vector) without looking at an image."""
        offsets = self.offsets()
        for frame in self.frames(views):
            for addresses in frame:
                if not self.side:
                    yield 1, addresses
                    continue
                x, y = addresses % 28, addresses // 28
                for polarity in (-1, 1):
                    for dx, dy in offsets:
                        yield polarity, 28 * ((y + dy) % 28) + (x + dx) % 28
