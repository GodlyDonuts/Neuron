"""Exercise integrity checks without accessing the network."""

import gzip
from hashlib import sha256
from io import BytesIO

import pytest

from neuron import data


def test_corrupt_cache_is_not_used(tmp_path):
    path = tmp_path / "train-images-idx3-ubyte.gz"
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.load_mnist(tmp_path)


def test_verified_download_is_cached(tmp_path, monkeypatch):
    compressed = gzip.compress(b"test")
    path = tmp_path / "new" / "example.gz"
    monkeypatch.setitem(data.SHA256, path.name, sha256(compressed).hexdigest())
    calls = []

    def response(url, timeout):
        calls.append(url)
        return BytesIO(compressed)

    monkeypatch.setattr(data.urllib.request, "urlopen", response)
    assert data._read(path) == b"test"
    assert data._read(path) == b"test"
    assert calls == [data.URL + path.name]
    assert path.read_bytes() == compressed
