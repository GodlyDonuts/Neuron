import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")

from neuron.predict import prepare  # noqa: E402


def test_both_polarities_and_transparency():
    canvas = np.zeros((100, 80), dtype=np.uint8)
    canvas[13:26, 8:60] = 255
    canvas[13:90, 47:60] = 255
    a = prepare(Image.fromarray(canvas))
    b = prepare(Image.fromarray(255 - canvas))
    transparent = Image.new("L", (80, 100), 0)
    transparent.putalpha(Image.fromarray(canvas))
    c = prepare(transparent)
    assert a.shape == (28, 28)
    assert 0 <= a.min() < a.max() <= 1
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(b, c)
    ys, xs = np.indices(a.shape)
    for coord in (xs, ys):
        assert abs((a * coord).sum() / a.sum() - 14) < 0.501


def test_blank_drawing_rejected():
    with pytest.raises(ValueError, match="No digit"):
        prepare(Image.new("L", (28, 28), 255))
