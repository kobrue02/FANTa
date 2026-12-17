"""Fake span adapter, OOV shards and tiny training config."""

import json

import pytest

from common.utils import vocab as vocab_module
from systems.pretraining import data_prep
from systems.pretraining import tokenizer_adapter as ta
from systems.pretraining.oov.train import TrainOovConfig


OOV_ID = 300

N_SPANS = 44


class _FakeAdapter:
    system = "fanta"
    vocab_size = OOV_ID + 2
    eos_id = OOV_ID + 1
    _hash_base = OOV_ID
    calls = 0
    crash_at = None

    @classmethod
    def load(cls, *a, **k):
        return cls()

    def encode_batch_with_oov(self, texts, langs=None):
        type(self).calls += 1
        if type(self).crash_at is not None and type(self).calls == type(self).crash_at:
            raise RuntimeError("simulated crash")
        out = []
        for t in texts:
            raw = t if isinstance(t, bytes) else t.encode()
            ids, oov, i = [], [], 0
            while i < len(raw):
                n = 1 + (raw[i] % 7)
                piece = raw[i : i + n]
                i += n
                if len(piece) == 1:
                    ids.append(piece[0])
                else:
                    ids.append(OOV_ID)
                    oov.append(piece)
            out.append((ids, oov))
        return out


def _prep(out_dir, shard_size, monkeypatch, max_docs=120):
    monkeypatch.setattr(ta.TokenizerAdapter, "load", _FakeAdapter.load)
    return data_prep.prep_dataset(
        dataset_name="synthetic", system="fanta", checkpoint_path="x", vocab_json_path="x", output_dir=str(out_dir),
        oov_bytes_cap=7, max_docs=max_docs, dedup=False, shard_size=shard_size, encode_batch_size=8,
        bucket_pool_multiplier=1,
    )


@pytest.fixture
def oov_shards(tmp_path, monkeypatch):
    _prep(tmp_path / "shards", 97, monkeypatch)
    spans = {vocab_module.BYTE_TO_UNICODE[97 + i % 20] + vocab_module.BYTE_TO_UNICODE[65 + i // 20]: i for i in range(N_SPANS)}
    (tmp_path / "vocab.json").write_text(json.dumps(spans))
    return str(tmp_path / "shards"), str(tmp_path / "vocab.json")


def _cfg(shard_dir, vocab_json, out_dir, **kw):
    base = dict(
        model_size="tiny", shard_dir=shard_dir, seq_len=40, per_device_batch_size=2, total_steps=24,
        learning_rate=3e-3, warmup_ratio=0.1, log_steps=4, val_fraction=0.2, eval_interval=12, eval_iters=3,
        save_steps=12, output_dir=str(out_dir), device="cpu", dtype="float32", num_workers=0, vocab_json=vocab_json,
        encoder_dim=32, encoder_layers=1, encoder_heads=2, decoder_dim=48, decoder_layers=2, decoder_heads=4, chunk_spans=7,
    )
    base.update(kw)
    return TrainOovConfig(**base)
