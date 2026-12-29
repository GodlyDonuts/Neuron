import numpy as np
import pytest

from neuron.model import gradients

torch = pytest.importorskip("torch")

from neuron.train import RECIPES, Measurements, export, gradient, logits  # noqa: E402


def test_quadratic_gradient_matches_autograd():
    torch.manual_seed(7)
    x = torch.randn(6, 5, dtype=torch.float64)
    w = torch.randn(10, 5, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.arange(6)
    scores = logits(x, w)
    loss = torch.nn.functional.cross_entropy(scores, targets, reduction="sum")
    loss.backward()
    err = scores.detach().softmax(1) - torch.nn.functional.one_hot(targets, 10)
    torch.testing.assert_close(gradient(x, err), w.grad)


@pytest.mark.parametrize("name", list(RECIPES))
def test_numpy_matches_training(name):
    recipe = RECIPES[name]
    torch.manual_seed(0)
    x = torch.rand(8, 28, 28)
    z = Measurements(recipe, "cpu")(x)
    if recipe.histogram:
        spec = recipe.histogram
        np.testing.assert_allclose(
            gradients(x.numpy(), spec, spec.tables()), z.numpy(), atol=3e-6
        )
    mean = z.mean(0)
    features = torch.nn.functional.pad(z - mean, (0, 1), value=recipe.constant)
    d = features.size(1)
    w = torch.randn(10, d, d) if recipe.quadratic else torch.randn(d, 10)
    expected = logits(features, w).numpy()
    model = export(w, mean, recipe)
    # The exporter rounds only the quadratic coefficients to binary16.
    np.testing.assert_allclose(
        model.scores(x.numpy()), expected, atol=3e-3 if recipe.quadratic else 1e-5
    )
