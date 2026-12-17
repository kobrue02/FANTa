"""A byte-capped top-up continues the earlier prep's prefix."""

import pytest

from systems.pretraining.data_prep import prep_dataset
from systems.tokenization.bpe.model import fit_bpe


LANGS = ["high_resource", "mid_resource", "low_resource_a"]

TRAIN_DOCS, HELDOUT_DOCS = {"high_resource": 30, "mid_resource": 20, "low_resource_a": 10}, 12


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "bpe.json"
    fit_bpe(["the quick brown fox jumps over the lazy dog"], vocab_size=270).tokenizer.save(str(path))
    return str(path)


def _prep(out_dir, checkpoint, **kw):
    args = dict(dataset_name="synthetic", system="bpe", checkpoint_path=checkpoint, output_dir=str(out_dir), langs=LANGS,
                dedup=False, shard_size=10**7, encode_batch_size=8, bucket_pool_multiplier=2, lang_batch_size=1)
    args.update(kw)
    return prep_dataset(**args)


@pytest.fixture
def train_meta(tmp_path, checkpoint):
    return _prep(tmp_path / "train", checkpoint, docs_per_language=TRAIN_DOCS)


def test_top_up_with_skip_docs_and_byte_caps_continues_the_prefix(tmp_path, checkpoint, train_meta):
    skip = {lang: c["docs"] for lang, c in train_meta["lang_counts"].items()}
    caps = {lang: 2 * train_meta["bytes_accepted_by_lang"][lang] // TRAIN_DOCS[lang] for lang in LANGS}
    top = _prep(tmp_path / "top", checkpoint, skip_docs_per_language=skip, bytes_per_language=caps)
    both = _prep(tmp_path / "both", checkpoint, docs_per_language={lang: TRAIN_DOCS[lang] + top["lang_counts"][lang]["docs"] for lang in LANGS})
    for lang in LANGS:
        assert top["lang_counts"][lang]["docs"] >= 2
        assert both["bytes_accepted_by_lang"][lang] == train_meta["bytes_accepted_by_lang"][lang] + top["bytes_accepted_by_lang"][lang]
        assert top["bytes_accepted_by_lang"][lang] >= caps[lang]
