"""Data preparation resumes and deduplicates correctly."""

import os

import pytest

from systems.pretraining.data_prep import prep_dataset
from systems.pretraining import tokenizer_adapter as tokenizer_adapter_module
from systems.tokenization.bpe.model import fit_bpe


@pytest.fixture
def bpe_checkpoint(tmp_path):
    sentences = [
        "the quick brown fox jumps over the lazy dog",
        "a small tokenizer trained only for this test",
        "resume support should not lose or duplicate any tokens",
    ]
    model = fit_bpe(sentences, vocab_size=300)
    path = tmp_path / "bpe_checkpoint.json"
    model.tokenizer.save(str(path))
    return str(path)


def _run(output_dir, bpe_checkpoint, max_docs=200, prefetch=False, prefetch_queue_size=None):
    return prep_dataset(
        dataset_name="synthetic",
        system="bpe",
        checkpoint_path=bpe_checkpoint,
        output_dir=str(output_dir),
        max_docs=max_docs,
        dedup=False,
        shard_size=500,
        encode_batch_size=8,
        bucket_pool_multiplier=1,
        prefetch=prefetch,
        prefetch_queue_size=prefetch_queue_size,
    )


def test_prefetch_resume_after_simulated_crash_matches_uninterrupted_run(tmp_path, bpe_checkpoint, monkeypatch):
    meta_full = _run(tmp_path / "full", bpe_checkpoint, prefetch=True)

    resumed_dir = tmp_path / "resumed"
    call_count = {"n": 0}
    real_encode_batch = tokenizer_adapter_module.TokenizerAdapter.encode_batch

    def flaky_encode_batch(self, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 5:
            raise RuntimeError("simulated crash")
        return real_encode_batch(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(tokenizer_adapter_module.TokenizerAdapter, "encode_batch", flaky_encode_batch)
        with pytest.raises(RuntimeError, match="simulated crash"):
            _run(resumed_dir, bpe_checkpoint, prefetch=True)

    assert not os.path.exists(resumed_dir / "shards_meta.json")
    assert os.path.exists(resumed_dir / "prep_checkpoint.json")

    meta_resumed = _run(resumed_dir, bpe_checkpoint, prefetch=True)

    assert os.path.exists(resumed_dir / "shards_meta.json")
    assert not os.path.exists(resumed_dir / "prep_checkpoint.json")
    assert meta_resumed["num_docs"] == meta_full["num_docs"]
    assert meta_resumed["total_tokens"] == meta_full["total_tokens"]
    assert meta_resumed["lang_counts"] == meta_full["lang_counts"]
    for name in meta_resumed["shard_files"]:
        assert os.path.exists(resumed_dir / name)


def test_prefetch_with_dedup_matches_non_prefetch_output(tmp_path, bpe_checkpoint, monkeypatch):
    from systems.pretraining import data_prep as data_prep_module

    def duplicate_heavy_stream(*args, **kwargs):
        docs = [
            "the quick brown fox jumps over the lazy dog again and again",
            "the quick brown fox jumps over the lazy dog again and again",
            "a completely different sentence about something else entirely",
            "the quick brown fox jumps over the lazy dog again and again today",
            "yet another unique sentence with its own distinct content here",
        ]
        for doc in docs:
            yield {"en": doc}

    def run(output_dir):
        monkeypatch.setattr(data_prep_module.corpora, "stream_groups", lambda *a, **k: duplicate_heavy_stream())
        return prep_dataset(
            dataset_name="synthetic",
            system="bpe",
            checkpoint_path=bpe_checkpoint,
            output_dir=str(output_dir),
            dedup=True,
            shard_size=500,
            encode_batch_size=2,
            bucket_pool_multiplier=1,
            prefetch=output_dir.name == "prefetch",
        )

    meta_plain = run(tmp_path / "plain")
    meta_prefetch = run(tmp_path / "prefetch")

    assert meta_plain["dropped_duplicate_docs"] > 0
    assert meta_prefetch["dropped_duplicate_docs"] == meta_plain["dropped_duplicate_docs"]
    assert meta_prefetch["dropped_duplicates_by_lang"] == meta_plain["dropped_duplicates_by_lang"]
    assert meta_prefetch["num_docs"] == meta_plain["num_docs"]
    assert meta_prefetch["total_tokens"] == meta_plain["total_tokens"]
    assert meta_prefetch["lang_counts"] == meta_plain["lang_counts"]
    assert meta_prefetch["shard_files"] == meta_plain["shard_files"]
    for name in meta_prefetch["shard_files"]:
        with open(tmp_path / "plain" / name, "rb") as f_plain, open(tmp_path / "prefetch" / name, "rb") as f_pre:
            assert f_plain.read() == f_pre.read()
