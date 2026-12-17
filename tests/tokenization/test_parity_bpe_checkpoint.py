"""A resumed parity BPE fit matches the uninterrupted one."""

import io
import os

import pytest
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Whitespace

import systems.tokenization.parity_bpe.checkpointed_fit as ckpt_fit
from systems.tokenization.parity_bpe.vendor import parity_aware_learn_bpe as vendor


_TRAIN = {
    "eng": ["the quick brown fox jumps over the lazy dog"] * 20,
    "deu": ["der schnelle braune fuchs springt ueber den faulen hund"] * 20,
}

_DEV = {
    "eng": ["the quick brown fox"] * 10,
    "deu": ["der schnelle braune fuchs"] * 10,
}

_LANGS = sorted(_TRAIN)


def _make_files(d):
    return [io.StringIO("\n".join(d[l]) + "\n") for l in _LANGS]


@pytest.fixture(autouse=True)
def _set_pre_tokenizer():
    vendor.pre_tokenizer = Sequence([Whitespace(), ByteLevel(use_regex=False)])


def _crash_after_n_saves(n):
    real_save = ckpt_fit._save_checkpoint
    count = {"n": 0}

    def flaky_save(path, state):
        real_save(path, state)
        count["n"] += 1
        if count["n"] == n:
            raise RuntimeError("simulated crash")

    def patch():
        ckpt_fit._save_checkpoint = flaky_save

    def restore():
        ckpt_fit._save_checkpoint = real_save

    return patch, restore


def test_moving_window_resume_matches_baseline(tmp_path):
    baseline_window = ckpt_fit.fit_checkpointed(
        _make_files(_TRAIN), _make_files(_DEV), 40, min_frequency=2,
        use_moving_window=True, window_size=5, alpha=1,
    )

    ckpt_path = str(tmp_path / "ckpt.pkl")
    patch, restore = _crash_after_n_saves(2)
    patch()
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            ckpt_fit.fit_checkpointed(
                _make_files(_TRAIN), _make_files(_DEV), 40, min_frequency=2,
                use_moving_window=True, window_size=5, alpha=1,
                checkpoint_path=ckpt_path, checkpoint_every=5,
            )
    finally:
        restore()
    assert os.path.exists(ckpt_path)

    resumed = ckpt_fit.fit_checkpointed(
        _make_files(_TRAIN), _make_files(_DEV), 40, min_frequency=2,
        use_moving_window=True, window_size=5, alpha=1,
        checkpoint_path=ckpt_path, checkpoint_every=5,
    )
    assert resumed == baseline_window
