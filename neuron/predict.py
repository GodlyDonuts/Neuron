"""Predict a single handwritten digit from a cropped image file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .model import Model


def prepare(image):
    """Convert dark-on-light or light-on-dark ink to an MNIST-style image."""
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    if rgba.getchannel("A").getextrema()[0] < 255:
        # Composite transparent drawings on a background contrasting with the ink.
        opacity = np.asarray(rgba.getchannel("A"))
        pixels = np.asarray(rgba.convert("L"))
        light = np.mean(pixels[opacity > 128]) > 127 if np.any(opacity > 128) else False
        base = Image.new("RGBA", rgba.size, "black" if light else "white")
        rgba = Image.alpha_composite(base, rgba)
    gray = np.array(rgba.convert("L"), dtype=np.float32)
    border = np.concatenate([gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]])
    bg = float(np.median(border))
    ink = np.maximum(0, bg - gray if bg > 127 else gray - bg)
    if ink.max() < 8:
        raise ValueError(
            "No digit found. Use one contrasting digit on a plain background."
        )
    ink /= ink.max()
    ink[ink < 0.10] = 0
    ys, xs = np.nonzero(ink)
    crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    scale = 20 / max(crop.shape)
    size = tuple(max(1, round(n * scale)) for n in crop.shape[::-1])
    tile = np.asarray(
        Image.fromarray(crop).resize(size, Image.Resampling.LANCZOS)
    ).clip(0, 1)
    y, x = np.indices(tile.shape)
    ix = round(14 - (x * tile).sum() / tile.sum())
    iy = round(14 - (y * tile).sum() / tile.sum())
    ix = int(np.clip(ix, 0, 28 - size[0]))
    iy = int(np.clip(iy, 0, 28 - size[1]))
    out = np.zeros((28, 28), dtype=np.float32)
    out[iy : iy + size[1], ix : ix + size[0]] = tile
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/edges.npz",
    )
    parser.add_argument(
        "--mnist",
        action="store_true",
        help="Use an existing 28x28 white-on-black image unchanged.",
    )
    args = parser.parse_args()
    try:
        with Image.open(args.image) as image:
            x = np.asarray(image.convert("L")) if args.mnist else prepare(image)
        scores = Model.load(args.model).scores(x)[0]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(int(scores.argmax()))


if __name__ == "__main__":
    main()
