"""Test the shipped files across independent implementations, offline."""

import hashlib
import json
import shutil
import subprocess

import numpy as np
import pytest

from neuron.single import ClockNeuron, Instant
from neuron.single.evaluate import CHECKPOINTS, RESULTS
from neuron.single.model import ROOT
from neuron.single.scene import read_scene, scene_voltage

REPORTS = json.loads(RESULTS.read_text())
FOLDER = ROOT / "models/single"


def test_artifacts():
    assert tuple(r["file"] for r in REPORTS) == CHECKPOINTS
    for r in REPORTS:
        path = FOLDER / r["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        assert path.stat().st_size == r["bytes"]
        cm = np.asarray(r["confusion_true_by_predicted"])
        assert cm.shape == (10, 10) and cm.sum() == 10000
        assert cm.trace() == r["correct"]
        assert r["errors"] + r["correct"] == r["count"]
        if path.suffix == ".n1":
            model = ClockNeuron.load(path)
            assert model.coefficients == r["coefficients"]
            assert len(r["correct_by_view"]) == model.route.views
            assert r["correct_by_view"][-1] == r["correct"]
            assert model.bound == r["voltage_bound"] < 2**53
            assert r["max_voltage"] <= model.bound
            if model.route.side:
                delta = (
                    r["revisions"]["wrong_to_right"] - r["revisions"]["right_to_wrong"]
                )
                assert r["correct"] - r["correct_by_view"][0] == delta
                for s in r["scenes"]:
                    assert (
                        s["both_correct"]
                        <= min(s["digit_correct"], s["location_correct"])
                        <= s["count"]
                    )
                    assert s["ticks"] <= model.route.gain


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is optional")
def test_browser_and_numpy():
    data = json.loads(
        subprocess.check_output(
            ["node", ROOT / "scripts/check_single.cjs", "--samples"]
        )
    )
    x = np.asarray(data["images"], np.uint8).reshape(10, 28, 28)
    canvas = np.zeros((len(x), 44, 44), np.uint8)
    for i, image in enumerate(x):
        top, left = divmod(i % 9, 3)
        canvas[i, 8 * top : 8 * top + 28, 8 * left : 8 * left + 28] = image
    for r in REPORTS:
        out = data["results"][r["name"]]
        path = FOLDER / r["file"]
        if path.suffix == ".n1":
            model = ClockNeuron.load(path)
            np.testing.assert_array_equal(model.voltage(x), out["values"])
            if model.route.side:
                for j in (0, 1):
                    h = scene_voltage(model, canvas, full=bool(j))
                    digits, loc = read_scene(model, h, full=bool(j))
                    answers = [row[j] for row in out["scenes"]]
                    for name, values in (
                        ("h", h),
                        ("digit", digits),
                        ("position", loc),
                    ):
                        np.testing.assert_array_equal(
                            [item[name] for item in answers], values
                        )
        else:
            model = Instant.load(path)
            np.testing.assert_allclose(
                model.voltage(x), out["values"], atol=1e-12, rtol=0
            )
        np.testing.assert_array_equal(model.predict(x), out["pred"])


@pytest.mark.skipif(not shutil.which("cc"), reason="C99 compiler is optional")
def test_c_replays_python(tmp_path):
    exe = tmp_path / "neuron-c"
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O3",
            "-Wall",
            "-Wextra",
            "-pedantic",
            ROOT / "scripts/neuron.c",
            "-o",
            exe,
        ],
        check=True,
    )
    x = np.random.default_rng(1234).integers(0, 256, (8, 28, 28), dtype=np.uint8)
    x[0].fill(0)
    x[1].fill(255)
    for name in CHECKPOINTS:
        if not name.endswith(".n1"):
            continue
        path = FOLDER / name
        model = ClockNeuron.load(path)
        raw = subprocess.check_output([exe, path], input=x.tobytes())
        values = np.loadtxt(raw.splitlines(), dtype=np.int64)
        np.testing.assert_array_equal(values[:, 0], model.predict(x))
        np.testing.assert_array_equal(values[:, 1], model.voltage(x))
    truncated = subprocess.run(
        [exe, FOLDER / "scan.n1"], input=b"123", capture_output=True
    )
    assert truncated.returncode != 0
