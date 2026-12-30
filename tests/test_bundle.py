"""Verify that reported and browser results refer to the shipped weights."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from neuron.model import Model

ROOT = Path(__file__).resolve().parents[1]


def test_saved_metrics():
    results = json.loads((ROOT / "results/test.json").read_text())
    assert {r["name"] for r in results} == {"linear", "compact", "edges", "pixels"}
    for r in results:
        path = ROOT / "models" / (r["name"] + ".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        assert Model.load(path).coefficients == r["coefficients"]
        cm = np.array(r["confusion_true_by_predicted"])
        assert cm.shape == (10, 10)
        assert cm.sum() == r["count"] == 10000
        assert cm.trace() == r["correct"]
        assert cm.trace() / 10000 == r["accuracy"]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is optional")
def test_browser_matches_numpy():
    demo = ROOT / "demo"
    js = "\n".join(
        (demo / src).read_text() for src in ("weights.js", "bytes.js", "inference.js")
    )
    js += """
const examples = [...bytes(bundle.samples), ...bundle.errors.flatMap(e=>[...bytes(e.image)])];
const scores = {};
for (const [name,spec] of Object.entries(bundle.models)) {
  const model = unpack(spec);
  scores[name] = Array.from({length:examples.length/784}, (_,i) => {
    const x=Float32Array.from(examples.slice(i*784,(i+1)*784), p => p/255);
    return [...score(x,model)];
  });
}
const mistakes=bundle.errors.map(e=>[e.label,e.guess]);
console.log(JSON.stringify({scores,images:examples,mistakes}));
"""
    out = subprocess.run(["node"], input=js, capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    x = np.array(data["images"], dtype=np.uint8).reshape(-1, 28, 28)
    assert set(data["scores"]) == {"linear", "compact", "edges"}
    for name, s in data["scores"].items():
        model = Model.load(ROOT / "models" / (name + ".npz"))
        np.testing.assert_allclose(model.scores(x), s, atol=1e-3)
    metrics = json.loads((ROOT / "results/test.json").read_text())
    reported = next(m for m in metrics if m["name"] == "edges")
    assert len(data["mistakes"]) == reported["errors"]
    assert all(label != guess for label, guess in data["mistakes"])
    np.testing.assert_array_equal(
        np.argmax(data["scores"]["edges"][10:], axis=1),
        [guess for _, guess in data["mistakes"]],
    )
