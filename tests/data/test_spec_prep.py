"""Spec-driven data preparation metadata merges across jobs."""

import json

import pytest
import yaml

from common.data.spec import shards_meta
from scripts.data_prep.merge_prep_shards import merge
from systems.pretraining import data_prep
from systems.tokenization.bpe.model import fit_bpe
from common.data.sources import streams


SPEC = {
    "name": "tiny", "corpora": {"fw2": {"source": "fineweb2"}},
    "roles": {
        "heldout": {"caps": {"docs_per_language": 3}, "parts": [
            {"name": "web", "corpus": "fw2", "languages": ["de", "sw"], "split": {"hf_split": "train", "start": 0, "stop": 3}}]},
        "pretrain": {"parts": [{"name": "web", "corpus": "fw2", "languages": ["de", "sw"], "split": {"hf_split": "train", "start": 3}}]},
    },
}


def _fake_stream(dataset, langs=None, config=None, is_lang_done=None, **kw):
    def one(lang):
        for i in range(40):
            yield {lang: lang + " " + "w" * (10 + i)}


    return streams.interleave_by_language({l: one(l) for l in langs}, is_lang_done=is_lang_done)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(data_prep.corpora, "stream_groups", _fake_stream)
    spec = tmp_path / "spec.yml"
    spec.write_text(yaml.safe_dump(SPEC))
    ck = tmp_path / "bpe.json"
    fit_bpe(["the quick brown fox"], vocab_size=270).tokenizer.save(str(ck))
    return str(spec), str(ck), tmp_path


def test_merge_sums_v2_metas_and_keeps_v1_when_a_job_is_old(env):
    spec, ck, tmp = env
    for i, lang in enumerate(("de", "sw")):
        data_prep.main(["--dataset", "fineweb2", "--system", "bpe", "--checkpoint", ck, "--langs", lang, "--output-dir",
                        str(tmp / "par" / f"job_{i:03d}"), "--spec", spec, "--role", "heldout", "--no-dedup"])
    merged = merge(str(tmp / "par"), str(tmp / "final"), sum_languages=True)
    assert merged["schema_version"] == 2 and set(merged["per_language"]) == {"de", "sw"}
    assert merged["per_source"]["fineweb2"]["docs"] == 6 and len(merged["jobs"]) == 2 and merged["spec"]["hash"]
    on_disk = shards_meta.read_shards_meta(str(tmp / "final"))
    assert on_disk["num_docs"] == 6 and on_disk["tokenizer"]["checkpoint"]["sha256"]
    p = tmp / "par" / "job_001" / "shards_meta.json"
    v1 = json.loads(p.read_text())
    v1["schema_version"] = 1
    p.write_text(json.dumps(v1))
    merge(str(tmp / "par"), str(tmp / "final1"), sum_languages=True)
    assert shards_meta.read_shards_meta(str(tmp / "final1"))["schema_version"] == 1
