"""The cached role equals the directly loaded role."""

import json
import threading

from common.data.spec import cache, loader
from tests.data_spec.helpers import _fake_stream, _spec


RAW = [
    {"eng_Latn": "Hello world, a long sentence.", "swh_Latn": "Habari dunia, sentensi ndefu.", "cmn_Hans": "你好世界", "cmn_Hant": "你好世界", "arz_Arab": "مرحبا", "hbs": "zdravo"},
    {"eng_Latn": "Second", "deu_Latn": "Zweiter"},
    {"swh_Latn": "peke yake"},
    {"eng_Latn": "Third thing here", "deu_Latn": "Dritte Sache"},
]


def _groups(source, split):
    return RAW


KW = {"stream_factory": _fake_stream, "group_loader": _groups}


def _assert_equal(spec, role, cache_dir, **kw):
    ref = loader.load_role(spec, role, validate_spec=False, **KW, **kw)
    got = cache.load_role_cached(spec, role, cache_dir, **kw)
    assert got.items == ref.items and ref.items == got.items
    assert got.report == ref.report
    assert got == ref and ref == got
    assert [dict(g) for g in got.groups()] == ref.groups() and list(got.groups()) == ref.groups()
    return ref, got


def test_two_concurrent_fillers_both_end_with_the_same_complete_cache(tmp_path):
    spec = _spec()
    out: list = []

    def run():
        out.append(cache.fill_role_cache(spec, "tokenizer_train_text", str(tmp_path), workers=2, validate_spec=False, **KW))

    cache.LOCK_POLL_SECONDS = 0.05
    ts = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(out) == 2 and out[0]["key_sha256"] == out[1]["key_sha256"]
    _assert_equal(spec, "tokenizer_train_text", str(tmp_path))


def test_fill_cli_roles_exit_code_noop_and_sentinel(tmp_path, monkeypatch, capsys):
    from scripts.data_prep import fill_spec_cache as cli
    from common.data.spec import schema as sch

    spec = _spec()
    path = tmp_path / "spec.yml"
    sch.dump_spec(spec, str(path))
    real = cache.loader.default_stream_factory
    monkeypatch.setattr(cache.loader, "default_stream_factory", _fake_stream)
    monkeypatch.setattr(cache, "_parallel_group_loader", lambda w: _groups)
    argv = ["--spec", str(path), "--cache-dir", str(tmp_path / "c"), "--roles", "tokenizer_train_text,tokenizer_train_anchor", "--workers", "2"]
    assert cli.main(argv) == 0
    sentinel = tmp_path / "c" / sch.spec_hash(spec) / "DONE"
    assert json.loads(sentinel.read_text())["roles"] == ["tokenizer_train_anchor", "tokenizer_train_text"]
    assert "tokenizer_train_text: 8 items" in capsys.readouterr().out
    assert cli.main(argv) == 0 and "no-op" in capsys.readouterr().out
    monkeypatch.setattr(cache.loader, "default_stream_factory", lambda s, l: (_ for _ in ()).throw(RuntimeError("down")))
    assert cli.main(argv + ["--force"]) == 1
    assert real is not None
