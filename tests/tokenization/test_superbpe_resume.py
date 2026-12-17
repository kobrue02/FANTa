"""SuperBPE resumes without redoing stage 1."""

import os

import pytest

import systems.tokenization.superbpe.model as sbpe


_SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "a small tokenizer trained only for this test",
    "resume support should not lose or duplicate any tokens",
    "hello world this is another sentence for training",
    "byte pair encoding merges the most frequent pairs first",
] * 20

_VOCAB_SIZE = 320


@pytest.fixture
def baseline():
    return sbpe.fit_superbpe(_SENTENCES, _VOCAB_SIZE, verbose=False)


def _crash_after_n_saves(n, path_filter=None):
    real_save = sbpe.helpers.save_merge_checkpoint
    count = {"n": 0}

    def flaky_save(path, sequences, merges):
        real_save(path, sequences, merges)
        if path_filter is None or path_filter in path:
            count["n"] += 1
            if count["n"] == n:
                raise RuntimeError("simulated crash")

    def patch():
        sbpe.helpers.save_merge_checkpoint = flaky_save

    def restore():
        sbpe.helpers.save_merge_checkpoint = real_save

    return patch, restore


def test_resume_past_completed_stage1_does_not_redo_it(tmp_path, baseline, monkeypatch):
    patch, restore = _crash_after_n_saves(2, path_filter="stage2")
    patch()
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            sbpe.fit_superbpe(_SENTENCES, _VOCAB_SIZE, verbose=False, checkpoint_dir=str(tmp_path), checkpoint_every=3)
    finally:
        restore()
    assert "stage1_result.json" in os.listdir(tmp_path)

    stage1_merges = baseline.num_stage1_merges
    real_fit_merges = sbpe._fit_merges

    def guarded_fit_merges(sequences, weights, num_merges, *args, **kwargs):
        if num_merges == stage1_merges:
            raise AssertionError("stage 1 was redone instead of being skipped via stage1_result.json")
        return real_fit_merges(sequences, weights, num_merges, *args, **kwargs)

    monkeypatch.setattr(sbpe, "_fit_merges", guarded_fit_merges)

    resumed = sbpe.fit_superbpe(_SENTENCES, _VOCAB_SIZE, verbose=False, checkpoint_dir=str(tmp_path), checkpoint_every=3)
    assert os.listdir(tmp_path) == []
    assert resumed.merges == baseline.merges
    assert resumed.id_to_bytes == baseline.id_to_bytes
