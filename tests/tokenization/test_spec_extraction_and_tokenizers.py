"""Vocabulary harvest from a data spec."""

import json

import pytest
import yaml

from common.data.spec import loader
from scripts.data_prep import extract_fanta_vocab as hv


SPEC = {
    "name": "tiny", "corpora": {"fw2": {"source": "fineweb2"}, "bq": {"source": "bouquet"}, "oldi": {"source": "oldi_seed"}},
    "roles": {
        "heldout": {"caps": {"docs_per_language": 3}, "parts": [
            {"name": "web", "corpus": "fw2", "languages": ["de", "sw"], "split": {"hf_split": "train", "start": 0, "stop": 3}}]},
        "vocab_harvest": {"plan": {"path": "PLAN"}, "caps": {"plan_fraction": 1.0, "min_bytes_per_language": 1},
                          "parts": [{"name": "web", "corpus": "fw2", "languages": ["de", "sw"], "split": {"hf_split": "train", "start": 3}}]},
        "tokenizer_train_text": {"caps": {"docs_per_language": 6}, "sampling": {"anchor_fraction": 0.25}, "parts": [
            {"name": "web", "corpus": "fw2", "languages": ["de", "sw"], "split": {"hf_split": "train", "start": 3}}]},
        "tokenizer_train_anchor": {"parts": [{"name": "oldi", "corpus": "oldi", "languages": ["de", "sw"], "split": {"hf_split": "seed"}}]},
        "tuning_dev": {"parts": [{"name": "dev", "corpus": "bq", "languages": ["de", "sw"], "split": {"hf_split": "dev"}}]},
    },
}


def _stream(source, lang):
    return iter({lang: f"{lang} sample text number {i} with words " * 3} for i in range(20))


def _groups(source, split):
    return [{"de": f"deutscher Satz {i} mit Worten", "sw": f"sentensi ya {i} kwa maneno"} for i in range(8)]


@pytest.fixture
def spec_file(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"sources": {"fineweb2": {"de": 600, "sw": 400}}}))
    d = json.loads(json.dumps(SPEC).replace('"PLAN"', json.dumps(str(plan))))
    path = tmp_path / "spec.yml"
    path.write_text(yaml.safe_dump(d))
    monkeypatch.setattr(loader, "default_stream_factory", _stream)
    monkeypatch.setattr(loader, "default_group_loader", _groups)
    return str(path)


def test_harvest_main_writes_vocab_and_provenance(spec_file, tmp_path, monkeypatch):
    from systems.tokenization.fanta import induction, inference

    monkeypatch.setattr(inference, "load_checkpoint", lambda *a, **k: object())
    monkeypatch.setattr(induction, "induce_spans_batch", lambda model, docs, device: [[w.encode() for w in d.split()] for d in docs])
    out = tmp_path / "v.json"
    hv.main(["--spec", spec_file, "--checkpoint", "ck.pt", "--device", "cpu", "--vocab-size", "10", "--vocab-out", str(out),
             "--vocab-stats-out", str(tmp_path / "s.json"), "--save-token-freq", "", "--vocab-preview", "0"])
    assert json.loads(out.read_text())
    side = json.loads((tmp_path / "v.json.provenance.json").read_text())
    h, prov = side["harvest"], side["_provenance"]
    assert h["num_languages"] == 2 and h["per_source"]["fineweb2"]["languages"] == 2
    assert h["per_language"]["sw"]["parts"]["web"]["range"][0] == 3
    assert prov["spec"]["hash"] and prov["spec"]["role"] == "vocab_harvest" and prov["vocab_json"]["sha256"]
