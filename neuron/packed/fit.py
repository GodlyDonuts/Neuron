"""Rebuild the five packed checkpoints from the original training split."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ..data import load_mnist
from ..single.model import ROOT
from .model import pack, pool, route_weights, routes

SOURCE_HASH = "f3f397e6e69726afc7f969883ec0e363fd0fa425e15b672736e83fe8f67b2c1e"
# Bits, quantization spacing, and fixed view budgets, chosen before testing.
CONFIGS = [(2, 36, [189]), (3, 22, [96, 189]), (4, 13, [50, 64])]


def covariance(x, addresses):
    ids = np.random.default_rng(7).integers(0, len(addresses), len(x))
    m = np.take_along_axis(x, addresses[ids], axis=1).astype("d")
    m -= m.mean(1, keepdims=True)
    a = m.T @ m
    a /= np.mean(a.diagonal())
    return a + 0.01 * np.eye(len(a))


def quantize(w, bits, spacing, a):
    # Minimize response error weighted by the calibration covariance.
    levels = 1 << bits
    z = (w - w.mean()) / spacing + (levels - 1) / 2
    target = a @ z
    rng = np.random.default_rng(44)
    best = np.inf
    for restart in range(5):
        u = np.rint(z + rng.normal(size=len(z)) * 0.2 * restart).clip(0, levels - 1)
        residual = a @ u - target
        for _ in range(6000):
            d = np.clip(np.rint(u - residual / a.diagonal()), 0, levels - 1) - u
            change = d * (2 * residual + d * a.diagonal())
            i = change.argmin()
            if change[i] >= -1e-6:
                break
            u[i] += d[i]
            residual += d[i] * a[i]
        loss = (u - z) @ residual
        if loss < best:
            chosen, best = u.copy(), loss
    return chosen.astype(np.uint8)


def choose_views(q, y, count):
    # Greedily cover examples with a strong true-class margin.
    rows, phase = np.arange(len(y)), 9 - y
    pos = q[rows, :, phase].copy()
    q[rows, :, phase] = -1e20
    neg = q.max(2)
    scale = np.median(np.abs(pos.max(1) - neg.max(1))) * 0.4
    pos, neg = pos.T.copy() / scale, neg.T.copy() / scale
    selected = []
    p, n = (np.full(len(y), -1e20, "f") for _ in range(2))
    for _ in range(count):
        margin = np.maximum(pos, p) - np.maximum(neg, n)
        loss = (np.maximum(0, 1 - margin).clip(max=3) + 0.5 * (margin < 0)).mean(1)
        loss[selected] = np.inf
        i = loss.argmin()
        selected.append(int(i))
        p, n = np.maximum(p, pos[i]), np.maximum(n, neg[i])
    return selected


def fit(images, labels, source, output):
    blob = source.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SOURCE_HASH:
        raise ValueError("Expected the original scan.n1")
    raw = np.frombuffer(blob[16:], "u1").astype(float)
    ids = np.random.default_rng(300).permutation(60000)[:8000]
    x = pool(images[ids].astype("f")).reshape(-1, 784)
    y = labels[ids].reshape(-1)
    addresses = routes()
    a = covariance(x, addresses)
    output.mkdir(parents=True, exist_ok=True)
    for bits, spacing, budgets in CONFIGS:
        w = quantize(raw, bits, spacing, a)
        limit = max([v for v in budgets if v < 189], default=0)
        if limit:
            q = x @ route_weights(w, addresses).T
            selected = choose_views(q.reshape(len(x), 189, 10), y, limit)
        for v in budgets:
            blob = pack(w, bits, range(189) if v == 189 else selected[:v])
            path = output / f"scan_{bits}b_{v}v.ns"
            path.write_bytes(blob)
            print(path, hashlib.sha256(blob).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--source", type=Path, default=ROOT / "models/single/scan.n1")
    parser.add_argument("--output", type=Path, default=Path("runs/packed"))
    args = parser.parse_args()
    fit(*load_mnist(args.data), args.source, args.output)


if __name__ == "__main__":
    main()
