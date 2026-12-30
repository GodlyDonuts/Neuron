"""Check the one-cell dynamics independently of MNIST and the training code."""

from dataclasses import replace

import numpy as np
import pytest

from neuron.single import ClockNeuron, Instant, Routing
from neuron.single.evaluate import information, translate


def test_invertible_clock():
    r = Routing(20, 11, 1, 1, 3, 1, 5, 3)
    assert r.views == 189 and r.ticks == 34020
    assert next(r.poses()) == (0, 0, 0, 0)
    for frame in r.frames():
        assert (np.sort(frame, axis=1) == np.arange(784)).all()
    with pytest.raises(ValueError):
        list(r.frames(190))


def test_exact_constructions_for_all_ten_answers():
    # Only one contact is nonzero. A single lit pixel picks the winning tick.
    direct = Routing()
    scan = Routing(side=1)
    p = scan.phases()
    contact = next(i for i in range(784) if len(set(p[:, i])) == 10)
    w = np.zeros(784, np.uint8)
    w[contact] = 1
    reset = ClockNeuron(-w.astype(np.int8), direct)
    clock = ClockNeuron(w, scan)
    for digit in range(10):
        x = np.zeros((28, 28), np.uint8)
        phase = 9 - digit
        if phase:
            x.flat[p[phase - 1, contact]] = 1
        assert reset.voltage(x)[0] == digit
        assert reset.predict(x)[0] == digit
        x.fill(0)
        x.flat[p[phase, contact]] = 1
        assert clock.voltage(x)[0] == 2 * scan.gain + 2 * digit + 1
        assert clock.predict(x)[0] == digit


@pytest.mark.parametrize("side", [0, 1, 2, 3, 4, 5])
def test_fused_equals_every_pulse(side):
    rng = np.random.default_rng(15 + side)
    r = Routing(dx=int(side > 0), sy=int(side > 0), divisor=5, side=side)
    w = rng.integers(0, 256, 784, dtype=np.uint8)
    model = ClockNeuron(w if side else w.view(np.int8), r, 0 if side else -30)
    images = rng.integers(0, 256, (2, 28, 28), dtype=np.uint8)
    out = np.stack(list(model.checkpoints(images)))
    np.testing.assert_array_equal(model.voltage(images), out[-1])
    for j, x in enumerate(images):
        trace = list(model.trace(x))
        assert len(trace) == r.ticks
        assert all(0 <= h <= model.bound < 2**53 for _, h in trace)
        assert [
            h for _, h in trace[r.ticks // r.views - 1 :: r.ticks // r.views]
        ] == list(out[:, j])
        if side:
            # An independent oracle finds the first maximum, including ties.
            m = side**2
            evidence = np.asarray([c for c, _ in trace]).reshape(-1, 2, m)[:, 1].sum(1)
            t = int(evidence.argmax())
            h = int(out[-1, j])
            assert h // r.gain == evidence[t]
            assert h % r.gain == m + 2 * m * (10 * r.views - 1 - t)
            assert model.predict(x)[0] == 9 - t % 10
            assert model.voltage(x, views=1)[0] == out[0, j]
        else:
            s = np.cumsum([0] + [c for c, _ in trace])
            assert model.predict(x)[0] == 9 - s.argmin()


def test_ties_saturation_and_worst_case():
    r = Routing(20, 11, 1, 1, 3, 1, 5, 3)
    x = np.stack([np.zeros((28, 28), np.uint8), np.full((28, 28), 255, np.uint8)])
    model = ClockNeuron(np.full(784, 255, np.uint8), r)
    h = model.voltage(x)
    assert h[1] > 2**32
    assert h[1] == r.gain * (r.side**2 * (1 + 255**2 * 784)) + r.ticks - r.side**2
    assert model.predict(x).tolist() == [9, 9]
    assert model.predict(x.astype(float) / 255).tolist() == [9, 9]
    direct = ClockNeuron(np.zeros(784, np.int8), Routing())
    assert direct.predict(x).tolist() == [9, 9]
    assert replace(direct, bias=-1).predict(x).tolist() == [0, 0]


@pytest.mark.parametrize("kind", ["reset", "scan", "switch"])
def test_exact_portable_format(kind, tmp_path):
    rng = np.random.default_rng(200)
    r = Routing(side=0 if kind == "reset" else 3)
    w = rng.integers(0, 2 if kind == "switch" else 255, 784, dtype=np.uint8)
    m = ClockNeuron(w if r.side else w.view(np.int8), r, 0 if r.side else -30291)
    path = tmp_path / "demo.n1"
    m.save(path)
    raw = path.read_bytes()
    assert len(raw) == (114 if kind == "switch" else 800)
    m2 = ClockNeuron.load(path)
    assert m2.bias == m.bias and m2.route == m.route
    np.testing.assert_array_equal(m2.weight, w if r.side else m.weight)
    for damaged in (
        raw[:-1],
        raw + b"?",
        b"!" + raw[1:],
        raw[:10] + bytes(1) + raw[11:],
    ):
        path.write_bytes(damaged)
        with pytest.raises(ValueError):
            ClockNeuron.load(path)


def test_guardrails():
    w = np.ones(784, np.int8)
    with pytest.raises(ValueError):
        ClockNeuron(w, Routing(side=1))
    with pytest.raises(ValueError):
        ClockNeuron(w[:-1], Routing())
    m = ClockNeuron(w, Routing())
    for bad in (
        np.zeros(784),
        np.zeros((0, 28, 28)),
        np.full((28, 28), np.nan),
        np.full((28, 28), -1.0),
        np.ones((28, 28), np.int32),
    ):
        with pytest.raises(ValueError):
            m.predict(bad)
    with pytest.raises(ValueError):
        m.predict(np.ones((28, 28)), views=2)


def test_instant_one_dot_and_fixed_intervals(tmp_path):
    rng = np.random.default_rng(33)
    x = rng.integers(0, 256, (7, 28, 28), dtype=np.uint8)
    m = Instant(rng.normal(size=784) * 0.01, 0.03)
    expected = 4.5 + 4.001 * np.tanh(x.reshape(7, 784) / 255 @ m.weight + 0.03)
    np.testing.assert_allclose(m.voltage(x), expected)
    assert m.decode(np.arange(10)).tolist() == [int(d) for d in m.order]
    path = tmp_path / "instant.npz"
    m.save(path)
    np.testing.assert_array_equal(m.predict(x), Instant.load(path).predict(x))


def test_metrics_and_zero_fill():
    assert information(np.eye(10)) == pytest.approx(np.log2(10), abs=1e-6)
    assert information(np.ones((10, 10))) == 0
    x = np.zeros((1, 28, 28), np.uint8)
    x[0, 0, 0] = x[0, -1, -1] = 1
    moved = translate(x, -2, -1)
    assert moved.sum() == 1 and moved[0, 26, 25] == 1


@pytest.mark.parametrize("full", [False, True])
def test_ninety_answers_one_voltage(full):
    from neuron.single.scene import (
        make_scenes,
        read_scene,
        scene_voltage,
        windows,
        window_views,
    )

    rng = np.random.default_rng(10)
    r = Routing(dx=1, dy=1, sx=1, sy=0, divisor=5, side=2)
    m = ClockNeuron(rng.integers(0, 256, 784, dtype=np.uint8), r)
    x = rng.integers(0, 256, (6, 28, 28), dtype=np.uint8)
    canvas, placements = make_scenes(x)
    assert canvas.shape == (6, 44, 44)
    assert placements.shape == (6,)
    h = scene_voltage(m, canvas, full=full)
    k = window_views(m, full)
    # Independent oracle, resetting at each window and comparing the nine
    # peak responses. The production search carries only the scalar.
    separate = np.stack([m.voltage(c, views=k) for c in windows(canvas)])
    best = (separate // r.gain).argmax(0)
    winner = separate[best, np.arange(len(x))]
    d, loc = read_scene(m, h, full=full)
    np.testing.assert_array_equal(loc, best)
    np.testing.assert_array_equal(d, m.decode(winner))
    np.testing.assert_array_equal(h, winner + (8 - best) * (20 * r.side**2 * k))
    single = 0
    for win in windows(canvas[0]):
        single = list(m.trace(win, start=single, views=k))[-1][-1]
    assert single == h[0]
    # A tie in every position must keep the very first phase.
    dark = np.zeros_like(canvas[0])
    d, loc = read_scene(m, scene_voltage(m, dark, full=full), full=full)
    assert (d[0], loc[0]) == (9, 0)
