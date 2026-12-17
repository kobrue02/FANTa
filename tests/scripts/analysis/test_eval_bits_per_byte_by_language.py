"""Smoke test of per-language bits per byte for the OOV model."""

import json
import math

import pytest

from scripts.analysis import eval_bits_per_byte_by_language as mod
from systems.pretraining.oov import train as train_oov
from tests.pretraining.oov.helpers import _cfg, _prep, oov_shards  # noqa: F401


def test_evaluate_oov_end_to_end(oov_shards, tmp_path, monkeypatch):  # noqa: F811
    shard_dir, vocab_json = oov_shards
    train_oov.train_oov(_cfg(shard_dir, vocab_json, tmp_path / "run", total_steps=4, save_steps=0, eval_interval=0))
    one = tmp_path / "one_shard"
    meta = _prep(one, 10**9, monkeypatch)
    half = meta["total_tokens"] // 2
    meta["lang_token_ranges"] = {"a": [0, half], "b": [half, meta["total_tokens"]]}
    meta["bytes_accepted_by_lang"] = {"a": 1000, "b": 2000}
    (one / "shards_meta.json").write_text(json.dumps(meta))
    args = mod.build_arg_parser().parse_args(["--checkpoint", str(tmp_path / "run" / "final.pt"), "--shard-dir", str(one),
                                              "--device", "cpu", "--dtype", "float32", "--batch-size", "2"])
    res = mod.evaluate(args)
    assert set(res["languages"]) == {"a", "b"} and all(math.isfinite(v["bits_per_byte"]) for v in res["languages"].values())
    for v in res["languages"].values():
        assert sum(v[k] for k in mod.PARTS) == pytest.approx(v["nats"], rel=1e-6)
    table = mod.breakdown(res["languages"])
    assert table.count("\n") == 2 and "oov-bytes" in table
