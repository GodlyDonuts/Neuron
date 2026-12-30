"""Use the same voltage to read a digit and its position on a larger canvas."""

from __future__ import annotations

import numpy as np

from .model import ClockNeuron, pixels


def make_scenes(images, *, stride=8, seed=793, jitter=False):
    """Place each digit at one of nine grid points, without consulting its label."""
    if type(stride) is not int or stride < 1:
        raise ValueError("Stride must be a positive integer")
    x = pixels(images)
    rng = np.random.default_rng(seed)
    positions = rng.integers(0, 9, len(x))
    side = 28 + 2 * stride
    canvas = np.zeros((len(x), side + 2, side + 2), np.uint8)
    offsets = rng.integers(-1, 2, (len(x), 2)) if jitter else np.zeros((len(x), 2), int)
    for i, (dx, dy) in enumerate(offsets):
        left = 1 + stride * (positions[i] % 3) + dx
        top = 1 + stride * (positions[i] // 3) + dy
        canvas[i, top : top + 28, left : left + 28] = x[i]
    return canvas[:, 1:-1, 1:-1], positions


def windows(scenes):
    """Read fixed, overlapping 28 by 28 windows from top left to bottom right."""
    z = np.asarray(scenes)
    if z.ndim == 2:
        z = z[None]
    if (
        z.ndim != 3
        or not len(z)
        or z.shape[1] != z.shape[2]
        or z.shape[1] <= 28
        or z.shape[1] % 2
    ):
        raise ValueError("Expected square, even-sided scenes larger than 28x28")
    stride = (z.shape[1] - 28) // 2
    for i in range(9):
        y, x = divmod(i, 3)
        top, left = y * stride, x * stride
        yield z[:, top : top + 28, left : left + 28]


def window_views(model: ClockNeuron, full=False):
    r = model.route
    if not r.side:
        raise ValueError("Use a scanning model")
    # First try just the unshifted slants. The longer search also looks
    # one pixel to either side and one pixel up or down inside each window.
    return r.views if full else (2 * r.sx + 1) * (2 * r.sy + 1)


def scene_voltage(model, scenes, *, full=False):
    """One continuous run. No resets or decisions at window boundaries."""
    views = window_views(model, full)
    h = 0
    for window in windows(scenes):
        h = model.voltage(window, views=views, start=h)
    return h


def read_scene(model, h, *, full=False):
    duration = window_views(model, full) * 20 * model.route.side**2
    age = np.asarray(h, dtype=np.int64) % model.route.gain
    return model.decode(h), (8 - age // duration).astype(np.uint8)


def locate(model, scenes, *, full=False):
    return read_scene(model, scene_voltage(model, scenes, full=full), full=full)
