"""Full-batch training. All virtual scores are tied to a single vector.

Only training needs PyTorch. The runtime uses integer recurrence instead of
materializing scores for the different digit and pose hypotheses.
"""

from __future__ import annotations

import numpy as np
import torch

from .model import ClockNeuron, pixels
from .routes import Routing


def _inverse(gram, ridge):
    gram = gram.double()
    gram.diagonal().add_(ridge)
    return torch.linalg.inv(gram).float()


def reset_gradient(x, hot, w, route, inverse, lower):
    """Cross-entropy on negative prefix sums. The empty prefix is digit 9."""
    increments = x @ w[inverse].T
    scores = torch.nn.functional.pad(-increments.cumsum(1), (1, 0))
    error = (hot - scores.softmax(1))[:, 1:] @ lower
    return (error.T @ x).gather(1, route).sum(0)


def fit_reset(images, labels, route=Routing(), *, ridge=2.0, steps=150, device="cpu"):
    if route.side:
        raise ValueError("Expected a nine-tick schedule")
    x = torch.as_tensor(pixels(images).copy(), device=device, dtype=torch.float32)
    x = torch.nn.functional.pad(x.flatten(1) / 255, (0, 1), value=1)
    hot = _targets(labels, device)
    p = torch.as_tensor(route.phases(), device=device, dtype=torch.long)
    p = torch.nn.functional.pad(p, (0, 1), value=784)
    inv = p.argsort(1)
    lower = x.new_ones((9, 9)).tril()
    # Exact loss curvature at the origin in coordinates of the single vector.
    q = lower.T @ lower / 10 - torch.outer(lower.sum(0), lower.sum(0)) / 100
    gram = x.T @ x
    g = torch.zeros_like(gram)
    for i in range(9):
        mixed = sum(q[i, j] * gram[:, p[j]] for j in range(9))
        g += mixed[p[i]]
    pre = _inverse(g, ridge)
    w = x.new_zeros(785)
    v = torch.zeros_like(w)
    for _ in range(steps):
        u = w + 0.81 * v
        grad = reset_gradient(x, hot, u, p, inv, lower) + ridge * u
        v = 0.81 * v - 0.39 * (pre @ grad)
        w += v
    scale = 127 / w[:-1].abs().max()
    return ClockNeuron(
        (w[:-1] * scale).round().cpu().numpy().astype(np.int8),
        route,
        round(float(w[-1] * 255 * scale)),
    )


def _targets(labels, device):
    index = 9 - torch.tensor(labels, dtype=torch.long, device=device)
    return torch.nn.functional.one_hot(index, 10).float()


def _sweep_mean(images, route, device):
    x = torch.tensor(pixels(images), dtype=torch.float32, device=device) / 255
    # The training equivalent of collecting side**2 adjacent raw samples.
    total = sum(torch.roll(x, (-dy, -dx), dims=(1, 2)) for dx, dy in route.offsets())
    return (total.flatten(1) / route.side**2).contiguous()


def scan_objective(x, hot, w, p, inv, temp, scale=1.0):
    """Summed cross-entropy and derivative after smooth pooling over poses."""
    z = ((x @ w[inv].T) * scale).reshape(len(x), -1, 10)
    if z.shape[1] == 1:
        logits = z[:, 0]
        error = logits.softmax(1) - hot
    else:
        a = z / temp
        high = a.amax(1, keepdim=True)
        exp = (a - high).exp()
        total = exp.sum(1, keepdim=True)
        logits = (high + total.log()).squeeze(1) * temp
        mix = exp / total
        error = ((logits.softmax(1) - hot)[:, None, :] * mix).flatten(1)
    loss = -(hot * logits.log_softmax(1)).sum()
    return loss, (error.T @ x).gather(1, p).sum(0) * scale


def _solve(x, hot, p, w, *, ridge, steps, end, warmup, batch):
    inv = p.argsort(1)
    gram = x.T @ x
    # Average input metric across routes. Unlike the loss Hessian, this
    # remains positive semidefinite when the best alignment changes.
    g = sum(gram[row[:, None], row[None, :]] for row in p) * (0.95 / len(p))
    pre = _inverse(g, ridge)
    mu = 0.85 if warmup else 0.8
    v = torch.zeros_like(w)
    for i in range(steps):
        temp = 1.2 * (end / 1.2) ** min(1.0, i / (steps * 0.8))
        u = w + mu * v
        grad = torch.zeros_like(u)
        for j in range(0, len(x), batch):
            _, step = scan_objective(
                x[j : j + batch], hot[j : j + batch], u, p, inv, temp
            )
            grad += step
        v = mu * v - 0.4 * (pre @ (grad + ridge * u))
        w += v
    return w


def fit_scan(
    images,
    labels,
    route,
    *,
    ridge=4.0,
    steps=110,
    end=0.5,
    warmup=120,
    device="cpu",
    batch=None,
):
    if not route.side:
        raise ValueError("Expected a scanning schedule")
    if batch is None:
        batch = len(images) if torch.device(device).type == "cuda" else 2048
    if min(steps, batch, ridge, warmup, end) <= 0:
        raise ValueError("Training settings must be positive")
    x = _sweep_mean(images, route, device)
    hot = _targets(labels, device)
    p = torch.as_tensor(
        np.concatenate(list(route.frames())), device=device, dtype=torch.long
    )
    w = x.new_zeros(784)
    for initial in (True, False):
        w = _solve(
            x,
            hot,
            p[:10] if initial else p,
            w,
            ridge=ridge,
            steps=warmup if initial else steps,
            end=end,
            warmup=initial,
            batch=len(images) if initial else batch,
        )
    # Every permutation sees the same total ink. Translation of the weight
    # vector therefore adds the same constant to every candidate response.
    span = w.max() - w.min()
    if not torch.isfinite(span) or span <= 0:
        raise ValueError("Degenerate fit")
    q = ((w - w.min()) * (255 / span)).round().cpu().numpy().astype(np.uint8)
    return ClockNeuron(q, route)


def fit_switch(images, labels, scan, *, steps=300, device="cpu", batch=None):
    """Optimize one 784-bit mask. A bit can change again after seven moves."""
    route = scan.route
    if not route.side:
        raise ValueError("Start with a trained scanning neuron")
    if batch is None:
        batch = len(images) if torch.device(device).type == "cuda" else 2048
    if batch <= 0 or steps < 0:
        raise ValueError("Invalid batch size or number of flips")
    x = _sweep_mean(images, route, device)
    x = x - x.mean(1, keepdim=True)
    hot = _targets(labels, device)
    p = torch.as_tensor(
        np.concatenate(list(route.frames())), device=device, dtype=torch.long
    )
    inv = p.argsort(1)
    w = torch.tensor(scan.weight > scan.weight.mean(), dtype=x.dtype, device=device)
    cooldown = torch.zeros_like(w)
    best_loss = float("inf")
    for i in range(steps + 1):
        loss, grad = x.new_zeros(()), torch.zeros_like(w)
        for j in range(0, len(x), batch):
            value, update = scan_objective(
                x[j : j + batch], hot[j : j + batch], w, p, inv, temp=0.8, scale=1.5
            )
            loss += value
            grad += update
        if loss.item() < best_loss:
            best_loss, best = loss.item(), w.clone()
        if i == steps:
            break
        # The first-order change is +grad for 0 -> 1 and -grad for 1 -> 0.
        costs = (1 - 2 * w) * grad
        index = costs.masked_fill(cooldown > 0, torch.inf).argmin()
        w[index] = 1 - w[index]
        cooldown -= 1
        cooldown[index] = 7
    return ClockNeuron(best.cpu().numpy().astype(np.uint8), route)
