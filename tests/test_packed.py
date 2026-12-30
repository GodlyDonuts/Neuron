"""Offline checks for the packed checkpoint, CLI and two replay implementations."""

import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from neuron.packed import DEFAULT_MODEL, PackedNeuron
from neuron.packed.model import MODELS, RESULTS, ROOT, pack, unpack


def examples():
    images = np.random.default_rng(2026).integers(0, 256, (14, 28, 28), dtype=np.uint8)
    images[0].fill(0)
    images[1].fill(255)
    return images


def test_shipped_scans():
    report = json.loads(RESULTS.read_text())
    assert {p.name for p in MODELS.glob("*.ns")} == set(report)
    assert DEFAULT_MODEL.name == "scan_4b_50v.ns"
    for name, stats in report.items():
        blob = (MODELS / name).read_bytes()
        w, ids = unpack(blob)
        assert pack(w, blob[3], ids) == blob
        model = PackedNeuron(blob)
        assert stats["model_sha256"] == hashlib.sha256(blob).hexdigest()
        assert stats["bytes"] == len(blob)
        assert stats["views"] == model.views
        assert stats["updates"] == model.count - 1
        assert model.bound == stats["max_state_bound"] < 2**31
        x = examples()
        pred = model.predict(x, check=True)
        # With uniform ink every form ties, so the first phase (9) wins.
        assert pred[0] == pred[1] == 9
        np.testing.assert_array_equal(pred, model.predict(x.astype("f") / 255))


def test_bad_models():
    blob = DEFAULT_MODEL.read_bytes()
    for bad in (
        b"",
        blob[:3],
        blob[:-1],
        b"BAD" + blob[3:],
        blob[:4] + bytes(24) + blob[28:],
        blob[:27] + b"\x80" + blob[28:],
    ):
        with pytest.raises(ValueError):
            PackedNeuron(bad)


def test_default_prediction(tmp_path):
    image = pytest.importorskip("PIL.Image")
    x = examples()[2]
    path = tmp_path / "input.png"
    image.fromarray(x).save(path)
    digit = subprocess.check_output(
        [sys.executable, "-m", "neuron.predict", str(path), "--mnist"], cwd=ROOT
    )
    assert int(digit) == PackedNeuron.load().predict(x)[0]


@pytest.mark.skipif(not shutil.which("cc"), reason="Optional C99 compiler")
def test_streaming_c(tmp_path):
    runner = tmp_path / "packed"
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O3",
            "-Wall",
            "-Wextra",
            "-DBATCH=5",
            ROOT / "scripts/packed.c",
            "-o",
            runner,
        ],
        check=True,
    )
    x = examples()
    for path in MODELS.glob("*.ns"):
        out = subprocess.check_output([runner, path], input=x.tobytes())
        assert out == PackedNeuron.load(path).predict(x).tobytes()
    assert (
        subprocess.run([runner, DEFAULT_MODEL], input=b"x", check=False).returncode != 0
    )


@pytest.mark.skipif(not shutil.which("node"), reason="Optional Node.js")
def test_offline_demo():
    js = "\n".join(
        (ROOT / "demo" / f).read_text()
        for f in [
            "bytes.js",
            "single-inference.js",
            "packed-weights.js",
            "packed-inference.js",
        ]
    )
    js += """
    const x = bytes(bundle.samples);
    const traces = {};
    for (const [key, item] of Object.entries(bundle.models)) {
      const rows = compilePacked(bytes(item.file));
      traces[key] = Array.from({length:10}, (_, i) =>
        runPacked(x.subarray(784*i,784*(i+1)),rows));
    }
    console.log(JSON.stringify({images:[...x], traces, models:bundle.models}));
    """
    data = json.loads(subprocess.check_output(["node"], input=js, text=True))
    x = np.array(data["images"], dtype=np.uint8).reshape(10, 784)
    for v in (50, 64):
        name = f"scan_4b_{v}v.ns"
        item = data["models"][str(v)]
        assert item["correct"] == json.loads(RESULTS.read_text())[name]["correct"]
        model = PackedNeuron.load(MODELS / name)
        h = np.zeros(10, np.int64)
        history = []
        for i, drive in enumerate((model.delta @ x.T).astype(np.int64), 1):
            h = np.maximum(0, h + model.count * drive + 1)
            if i % 10 == 9:
                history.append(h)
        np.testing.assert_array_equal(np.array(history).T, data["traces"][str(v)])
    assert [d % 10 for d in data["traces"]["50"][4]] == [4] * 5 + [9] * 3 + [4] * 42
