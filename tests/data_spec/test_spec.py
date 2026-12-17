"""Data spec validation and hashing."""

import copy
import os

import pytest

from common.data.spec import schema, checks as V


CONFIGS = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "data")


def _base() -> dict:
    return {
        "name": "t", "version": 1,
        "corpora": {"fw2": {"source": "fineweb2"}, "edu": {"source": "fineweb_edu_en"}, "opus": {"source": "opus100_docs"},
                    "opus_pairs": {"source": "opus100"}, "bq": {"source": "bouquet"}, "fl": {"source": "flores_plus"},
                    "oldi": {"source": "oldi_seed"}},
        "roles": {
            "heldout": {"parts": [{"name": "web", "corpus": "fw2", "languages": ["de", "fr"], "split": {"hf_split": "train", "start": 0, "stop": 5}},
                                  {"name": "opus", "corpus": "opus", "languages": ["de"], "split": {"hf_split": "train", "start": 0, "stop": 5}}]},
            "tokenizer_train_text": {"sampling": {"anchor_fraction": 0.25},
                                     "parts": [{"name": "web", "corpus": "fw2", "languages": ["de", "fr"], "split": {"hf_split": "train", "start": 5, "stop": 15}}]},
            "tokenizer_train_anchor": {"parts": [{"name": "oldi", "corpus": "oldi", "split": {"hf_split": "seed"}},
                                                  {"name": "fl_dev", "corpus": "fl", "split": {"hf_split": "dev"}},
                                                  {"name": "opus", "corpus": "opus_pairs", "languages": ["de"], "split": {"hf_split": "train", "start": 80, "stop": 100}}]},
            "vocab_harvest": {"parts": [{"name": "web", "corpus": "fw2", "languages": ["de"], "split": {"hf_split": "train", "start": 5}}]},
            "tokenizer_eval": {"parts": [{"name": "bq_test", "corpus": "bq", "split": {"hf_split": "test"}},
                                          {"name": "fl_devtest", "corpus": "fl", "split": {"hf_split": "devtest"}},
                                          {"name": "mix_heldout", "ref_role": "heldout"}]},
            "tuning_dev": {"parts": [{"name": "bq_dev", "corpus": "bq", "split": {"hf_split": "dev"}}]},
            "pretrain": {"plan": {"path": "plan.json"}, "parts": [{"name": "web", "corpus": "fw2", "languages": ["de", "fr"], "split": {"hf_split": "train", "start": 5}}]},
        },
    }


def _spec(mutate=None) -> schema.DataSpec:
    d = copy.deepcopy(_base())
    if mutate:
        mutate(d)
    return schema.spec_from_dict(d)


def _codes(report: V.ValidationReport, level: str = "error") -> set[str]:
    return {i.code for i in report.issues if i.level == level}


def test_legacy_unknown_and_noncanonical_inputs_are_rejected():
    r = V.validate(_spec(lambda d: d["corpora"].update(old={"source": "glot500"}) or d["roles"]["pretrain"]["parts"].append(
        {"name": "g", "corpus": "old", "languages": ["de"], "split": {"hf_split": "train", "start": 5}})))
    assert "bad_source" in _codes(r) and "legacy" in r.render()
    r = V.validate(_spec(lambda d: d["roles"]["pretrain"]["parts"][0].update(languages=["deu_Latn"])))
    assert "noncanonical_language" in _codes(r) and "'de'" in r.render()
    r = V.validate(_spec(lambda d: d["roles"]["pretrain"]["parts"][0].update(languages=["en"])))
    assert "unsupported_language" in _codes(r)
    r = V.validate(_spec(lambda d: d["roles"]["pretrain"]["parts"][0].update(corpus="missing")))
    assert "unknown_corpus" in _codes(r)


def test_cli_validate_and_hash(capsys):
    from common.data.spec import loader
    with pytest.raises(SystemExit) as e:
        loader.main(["validate", "--spec", os.path.join(CONFIGS, "mix_mid.yml")])
    assert e.value.code == 0 and "0 error(s)" in capsys.readouterr().out
    loader.main(["hash", "--spec", os.path.join(CONFIGS, "mix_mid.yml")])
    assert len(capsys.readouterr().out.strip()) == 64
    loader.main(["describe", "--spec", os.path.join(CONFIGS, "mix_large.yml")])
    assert "[heldout]" in capsys.readouterr().out
