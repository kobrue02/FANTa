"""Spec-mode tokenizer evaluation records its origin."""

import json
import os

from common.data.spec import load_spec
from common.eval import cross_tokenizer, spec_eval


SPEC_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "data", "mix_mid.yml")


def _loaders():
    asked = []

    def group_loader(source, split):
        asked.append((source, split))
        key = {"bouquet": "eng_Latn", "flores_plus": "eng_Latn"}[source]
        return [{key: f"{source} {split} {i}", "deu_Latn": f"d{i}", "hbs": "zzz"} for i in range(4)]

    def stream_factory(source, lang):
        return iter({lang: f"{lang} document {i} with some words"} for i in range(520))

    return asked, group_loader, stream_factory


class _FakeModel:
    pass


def _induce(model, sequences_by_lang, args):
    return {lang: (lambda raw: [raw[i:i + 3] for i in range(0, len(raw), 3)]) for lang in sequences_by_lang}


def test_cli_spec_mode_records_spec_hash_and_parts(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    asked, gl, sf = _loaders()
    real = spec_eval.load_eval_corpora
    monkeypatch.setattr(spec_eval, "load_eval_corpora", lambda spec, parts, **kw: real(spec, parts, langs=["en", "de"], group_loader=gl, stream_factory=sf))
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps({"a": 0}))
    out = tmp_path / "res.json"
    cross_tokenizer.run_eval_cli(
        ["--checkpoint", str(vocab_path), "--eval-data-source", "spec", "--spec", SPEC_PATH, "--output", str(out), "--vocab-json", str(vocab_path),
         "--result-key", "tok"], "tok", lambda path, device: _FakeModel(), _induce)
    data = json.load(open(out))
    prov = data["_provenance"]
    assert prov["spec"]["hash"] == load_spec(SPEC_PATH).spec_hash() and prov["spec"]["role"] == "tokenizer_eval"
    assert {p["part"] for p in prov["spec"]["parts"]} >= {"bouquet_test", "flores_devtest"}
    assert prov["eval"]["key_space"] == "canonical" and prov["eval"]["anchor_lang"] == "en"
    assert "unmapped_keys" in prov["eval"] and "hbs" in json.dumps(prov["eval"]["unmapped_keys"])
    entry = data["tok"]
    assert "en" in entry["per_lang_compression"] and set(entry["eval_parts"]) == {"flores_devtest", "mix_heldout"}
    assert entry["eval_parts"]["mix_heldout"]["per_language"]["en"]["oov_token_share"] >= 0
    assert ("bouquet", "dev") not in asked and "token_freq" not in entry
