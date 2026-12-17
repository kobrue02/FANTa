"""The cached tokenizer_eval parts equal the directly loaded ones."""

import os

import pytest

from common.data.spec import cache, load_spec
from common.eval import spec_eval


SPEC_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "data", "mix_mid.yml")

ALL = ["bouquet_test", "flores_devtest", "mix_heldout"]

ASKED: list = []


def _group_loader(source, split):
    ASKED.append((source, split))
    key = {"bouquet": "eng_Latn", "flores_plus": "eng_Latn"}[source]
    return [{key: f"{source} {split} {i}", "deu_Latn": f"d{i}", "swh_Latn": f"s{i}", "hbs": "zzz"} for i in range(4)]


def _stream(source, lang):
    return iter({lang: f"{lang} {source} document {i} with some words"} for i in range(520))


KW = {"group_loader": _group_loader, "stream_factory": _stream}


@pytest.fixture(scope="module")
def spec():
    return load_spec(SPEC_PATH)


def test_fill_cli_fills_eval_parts_and_reruns_as_noop(spec, tmp_path, monkeypatch, capsys):
    from scripts.data_prep import fill_spec_cache as cli

    monkeypatch.setattr(cache.loader, "default_stream_factory", _stream)
    monkeypatch.setattr(cache, "_parallel_group_loader", lambda w: _group_loader)
    argv = ["--spec", SPEC_PATH, "--cache-dir", str(tmp_path), "--roles", "tokenizer_eval", "--workers", "4"]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert all(f"tokenizer_eval.{p}:" in out for p in ALL)
    assert cli.main(argv) == 0 and capsys.readouterr().out.count("no-op") == 3
    assert spec_eval.load_eval_corpora(spec, ALL, spec_cache_dir=str(tmp_path)) == spec_eval.load_eval_corpora(spec, ALL, spec_cache_dir="", **KW)
