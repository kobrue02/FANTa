"""MorphScore gold selection follows the held-out protocol."""

import argparse
import json

import pytest

from common.eval import cross_tokenizer


MS = "morphscore_ud"


def _gold_dir(tmp_path):
    d = tmp_path / "gold"
    d.mkdir(exist_ok=True)
    with open(d / "hin_Deva.jsonl", "w", encoding="utf-8") as f:
        for i in range(60):
            f.write(json.dumps({"word": f"क{i}", "morphs": ["क", str(i)], "source": MS}, ensure_ascii=False) + "\n")
        for i in range(10):
            f.write(json.dumps({"word": f"ख{i}", "morphs": ["ख", str(i)], "source": "sadilar_nchlt_surface"}, ensure_ascii=False) + "\n")
    with open(d / "zul_Latn.jsonl", "w", encoding="utf-8") as f:
        for i in range(60):
            f.write(json.dumps({"word": f"zu{i}", "morphs": ["zu", str(i)], "source": "sadilar_nchlt_surface"}) + "\n")
    return d


def _args(gold_dir, **kw):
    base = dict(morphology_gold_dir=str(gold_dir), morphscore_gold_dir=None, morphscore_protocol="heldout", morphscore_sources=MS,
                morph_holdout_frac=None, morph_holdout_langs=None, morphology_protocol="heldout")
    return argparse.Namespace(**{**base, **kw})


def test_gold_selection_follows_the_heldout_protocol_and_source_filter(tmp_path):
    d = _gold_dir(tmp_path)
    gold, info = cross_tokenizer.prepare_morphscore_gold(_args(d), None, canonical=False)
    assert set(gold) == {"hin_Deva"} and all(tag == MS for _m, tag in gold["hin_Deva"].values())
    assert 0 < len(gold["hin_Deva"]) < 60 and info["protocol"] == "heldout" and info["source_tags"] == [MS]
    allg, linfo = cross_tokenizer.prepare_morphscore_gold(_args(d, morphscore_protocol="legacy_all", morphscore_sources="all"), None, False)
    assert len(allg["hin_Deva"]) == 70 and "LEAK-6" in linfo["warning"] and set(allg) == {"hin_Deva", "zul_Latn"}
    langs, _ = cross_tokenizer.prepare_morphscore_gold(
        _args(d, morphscore_sources="all", morph_holdout_langs="zul_Latn"), None, False)
    assert set(langs) == {"zul_Latn"} and len(langs["zul_Latn"]) == 60
    canon, cinfo = cross_tokenizer.prepare_morphscore_gold(_args(d, morphscore_sources="all", morph_holdout_langs="zul_Latn"), None, True)
    assert set(canon) == {"zu"} and cinfo["key_space"] == "canonical"
    with pytest.raises(SystemExit):
        cross_tokenizer.prepare_morphscore_gold(_args(d, morphology_gold_dir=None), None, False)
