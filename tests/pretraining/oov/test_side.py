"""OOV data preparation resumes correctly."""

import os

import numpy as np
import pytest

from systems.pretraining.oov import side as oov_side
from tests.pretraining.oov.helpers import _FakeAdapter, _prep


def _flatten(out_dir, meta):
    ids, lens, data = [], [], bytearray()
    for name in meta["shard_files"]:
        ids.append(np.fromfile(os.path.join(out_dir, name), dtype=np.uint16 if meta["dtype"] == "uint16" else np.uint32))
        ln, by, _ = (os.path.join(out_dir, n) for n in oov_side.side_names(name))
        lens.append(np.fromfile(ln, dtype=np.uint8))
        data += open(by, "rb").read()
    return np.concatenate(ids), np.concatenate(lens), bytes(data)


def test_prep_resume_matches_uninterrupted(tmp_path, monkeypatch):
    full = _prep(tmp_path / "full", 97, monkeypatch)
    _FakeAdapter.calls, _FakeAdapter.crash_at = 0, 9
    with pytest.raises(RuntimeError, match="simulated crash"):
        _prep(tmp_path / "res", 97, monkeypatch)
    assert os.path.exists(tmp_path / "res" / "prep_checkpoint.json")
    _FakeAdapter.crash_at = None
    resumed = _prep(tmp_path / "res", 97, monkeypatch)
    a, b = _flatten(tmp_path / "full", full), _flatten(tmp_path / "res", resumed)
    assert a[0].tolist() == b[0].tolist() and a[1].tolist() == b[1].tolist() and a[2] == b[2]
