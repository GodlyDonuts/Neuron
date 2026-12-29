"""Small deterministic tests. No downloads or GPU required."""

from pathlib import Path

import numpy as np
import pytest

from neuron.data import split_indices
from neuron.model import Model, Histogram, gradients, deskew

ROOT = Path(__file__).resolve().parents[1]


def test_split():
    tr, va = split_indices()
    assert (len(tr), len(va)) == (54000, 6000)
    np.testing.assert_array_equal(np.sort(np.concatenate((tr, va))), np.arange(60000))
    np.testing.assert_array_equal(va, split_indices()[1])


def test_direct_head_is_exactly_one_matrix_and_bias():
    path = ROOT / "models/linear.npz"
    m = Model.load(path)
    x = np.arange(3 * 784, dtype=np.uint8).reshape(3, 28, 28)
    with np.load(path) as coeff:
        assert set(coeff.files) == {"weight", "bias"}
        simple = (x.reshape(3, -1).astype(np.float32) / 255) @ coeff["weight"] + coeff[
            "bias"
        ]
    assert m.coefficients == 7850
    np.testing.assert_allclose(m.scores(x), simple, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(m.predict(x), simple.argmax(1))


def test_input_validation():
    m = Model.load(ROOT / "models/linear.npz")
    for x in [
        np.zeros(784),
        np.ones((1, 28, 28)) * 255,
        np.full((28, 28), np.nan),
        np.zeros((0, 28, 28)),
        np.zeros((28, 28, 3)),
    ]:
        with pytest.raises(ValueError):
            m.scores(x)


def test_center_and_blank():
    x = np.zeros((2, 28, 28), dtype=np.float32)
    x[1, 7, 22] = 1
    out = deskew(x, 0.7)
    np.testing.assert_array_equal(out[0], 0)
    np.testing.assert_allclose(out[1, 13:15, 13:15], 0.25)
    spec = Histogram()
    h = gradients(x, spec, spec.tables())
    np.testing.assert_allclose(np.linalg.norm(h, axis=1), [0, 1], rtol=1e-6)


def test_unordered_quadratic_pairs(tmp_path):
    spec = Histogram(cells=1, bins=3)
    m = Model(np.ones((3, 10)), np.arange(10), np.arange(60).reshape(6, 10), spec)
    path = tmp_path / "pairs.npz"
    m.save(path)
    restored = Model.load(path)
    assert restored.coefficients == 100
    x = np.random.default_rng(10).random((9, 28, 28), dtype=np.float32)
    h = gradients(x, spec, spec.tables())
    products = np.stack(
        [h[:, i] * h[:, j] for i in range(3) for j in range(i, 3)], axis=1
    )
    expected = (
        h.sum(1)[:, None] + np.arange(10) + products @ np.arange(60).reshape(6, 10)
    )
    np.testing.assert_allclose(
        restored.scores(x, batch_size=3), expected, rtol=2e-6, atol=1e-5
    )


@pytest.mark.parametrize(
    "path", sorted((ROOT / "models").glob("*.npz")), ids=lambda p: p.stem
)
def test_shipped_model(path):
    m = Model.load(path)
    x = np.random.default_rng(42).integers(0, 256, (5, 28, 28), dtype=np.uint8)
    scores = m.scores(x)
    assert scores.shape == (5, 10) and np.isfinite(scores).all()
    np.testing.assert_allclose(scores[1], m.scores(x[1])[0], atol=1e-3)
    np.testing.assert_allclose(scores, m.scores(x.astype(np.float32) / 255))


def test_validation_folds_are_disjoint():
    parts = [split_indices(i)[1] for i in range(10)]
    assert len(np.unique(np.concatenate(parts))) == 60000
    with pytest.raises(ValueError):
        split_indices(10)
