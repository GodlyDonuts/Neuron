"""Check the gradients of the training-only reformulations against autograd."""

import numpy as np
import pytest

from neuron.single import Routing

torch = pytest.importorskip("torch")

from neuron.single.fit import (  # noqa: E402
    fit_scan,
    fit_reset,
    fit_switch,
    reset_gradient,
    scan_objective,
)


def fixture(steps):
    rng = torch.Generator().manual_seed(432)
    p = torch.stack([torch.randperm(7, generator=rng) for _ in range(steps)])
    x = torch.randn((12, 7), generator=rng, dtype=torch.float64)
    w = torch.randn(7, generator=rng, dtype=x.dtype, requires_grad=True)
    hot = torch.nn.functional.one_hot(torch.arange(12) % 10, 10).double()
    return p, x, w, hot


def test_gradient_of_reset_loss():
    p, x, w, hot = fixture(9)
    lower = torch.ones((9, 9), dtype=x.dtype).tril()
    increment = x[:, p] @ w
    logits = torch.nn.functional.pad(-increment.cumsum(1), (1, 0))
    loss = -(hot * logits.log_softmax(1)).sum()
    loss.backward()
    got = reset_gradient(x, hot, w.detach(), p, p.argsort(1), lower)
    torch.testing.assert_close(got, w.grad)


@pytest.mark.parametrize("views,scale", [(1, 1.0), (3, 1.0), (5, 1.5)])
def test_soft_alignment(views, scale):
    p, x, w, hot = fixture(views * 10)
    temp = 0.6
    z = (x[:, p] @ w).reshape(len(x), views, 10) * scale
    scores = temp * (z / temp).logsumexp(1)
    loss = -(hot * scores.log_softmax(1)).sum()
    loss.backward()
    value, gradient = scan_objective(x, hot, w.detach(), p, p.argsort(1), temp, scale)
    torch.testing.assert_close(value, loss)
    torch.testing.assert_close(gradient, w.grad)


def test_tiny_training_runs_and_quantization():
    rng = np.random.default_rng(11)
    x = rng.integers(0, 256, (30, 28, 28), dtype=np.uint8)
    y = np.tile(np.arange(10), 3)
    reset = fit_reset(x, y, steps=3)
    assert reset.weight.dtype == np.int8 and reset.coefficients == 785
    m = fit_scan(x, y, Routing(sx=1, side=1, divisor=5), warmup=3, steps=3, batch=10)
    assert m.weight.min() == 0 and m.weight.max() == 255 and m.bias == 0
    s = fit_switch(x, y, m, steps=3, batch=10)
    assert s.binary and s.route == m.route
