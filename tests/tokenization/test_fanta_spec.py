"""End-to-end spec-driven FANTA training on tiny data."""

import json

import torch

from common.data.spec import schema
from systems.tokenization.fanta import spec_data as sdm
from systems.tokenization.fanta import train as fanta_train


ANCHOR_RAW = [
    {"eng_Latn": "the cat sat on the mat", "deu_Latn": "die Katze sass auf der Matte hier", "swh_Latn": "paka aliketi", "arz_Arab": "abcdef"},
    {"eng_Latn": "a dog ran home fast", "deu_Latn": "ein Hund rannte schnell nach Hause", "swh_Latn": "mbwa alikimbia", "arz_Arab": "ghijkl"},
    {"eng_Latn": "birds sing in spring", "deu_Latn": "Voegel singen im Fruehling", "swh_Latn": "ndege huimba", "arz_Arab": "mnopqr"},
]

DEV_RAW = [{"eng_Latn": "good morning", "deu_Latn": "guten Morgen"}, {"eng_Latn": "thank you", "deu_Latn": "vielen Dank"}]


def _stream(source, lang):
    n = {"de": 12, "fr": 12, "sw": 12}.get(lang, 0)
    return iter({lang: f"{lang} doc {i} " + "lorem ipsum dolor " * 3} for i in range(n))


def _groups(source, split):
    return DEV_RAW if source == "bouquet" else ANCHOR_RAW


def _spec(schedule=None, fraction=0.25, balance="uniform"):
    sampling = {"per_language_balance": balance}
    if schedule:
        sampling["schedule"] = schedule
    else:
        sampling["anchor_fraction"] = fraction
    return schema.spec_from_dict({
        "name": "tiny",
        "corpora": {"fw2": {"source": "fineweb2"}, "oldi": {"source": "oldi_seed"}, "bq": {"source": "bouquet"}},
        "roles": {
            "tokenizer_train_text": {"sampling": sampling, "caps": {"max_doc_bytes": 64}, "parts": [
                {"name": "web", "corpus": "fw2", "languages": ["de", "fr", "sw"], "caps": {"docs_per_language": 6},
                 "split": {"hf_split": "train", "start": 4, "stop": 12}}]},
            "tokenizer_train_anchor": {"parts": [{"name": "oldi", "corpus": "oldi", "languages": "@all", "split": {"hf_split": "seed"}}]},
            "tuning_dev": {"parts": [{"name": "dev", "corpus": "bq", "languages": "@all", "split": {"hf_split": "dev"}}]},
        },
    })


def _data(spec=None, seed=0, **opt):
    opts = sdm.SpecOptions(data_spec="x.yml", **opt)
    return sdm.build_spec_data(spec or _spec(), opts, group_sample_size=8, seed=seed,
                               loader_kwargs={"stream_factory": _stream, "group_loader": _groups})


def _cfg(**kw):
    base = dict(dim=16, window=4, num_frontier_layers=1, num_frontier_heads=2, block_hidden_size=16, num_block_layers=1,
                max_steps=4, group_sample_size=8, learning_rate=3e-3, lr_scheduler_type="constant", warmup_ratio=0.0,
                vocab_size=300, log_steps=1, max_seq_length=64)
    base.update(kw)
    return fanta_train.FantaConfig(**base)


def test_end_to_end_spec_run_writes_checkpoint_provenance_sidecar_and_result_json(tmp_path):
    data = _data(step_sequences=12, eval_every_steps=2)
    cfg = _cfg(output_dir=str(tmp_path / "f.pt"), lambda_fair=1.0, lambda_rate=1.0, max_eval_samples=2, run_name="t")
    trainer = fanta_train.FantaTrainer(cfg, data.anchor_groups, eval_groups=data.dev_groups, spec_data=data)
    trainer.train()
    ckpt = torch.load(cfg.output_dir, weights_only=False)
    assert ckpt["provenance"]["spec_hash"] == data.spec_hash and "state_dict" in ckpt and "config" in ckpt
    side = json.loads((tmp_path / "f.pt.provenance.json").read_text())
    assert side["spec_hash"] == data.spec_hash and side["config"]["vocab_size"] == 300 and "tokenizer_train_text" in side["lineage"]
    assert trainer.summary["steps_run"] == 4 and trainer.summary["anchor_used"] == "en"
    path = sdm.write_training_result(data, trainer, cfg, None)
    payload = json.loads(open(path).read())
    assert payload["_provenance"]["spec"]["hash"] == data.spec_hash and "fairness" in payload and payload["kind"] == "fanta_training"
    assert cfg.anchor_lang == "en"


def _fill(tmp_path, spec):
    from common.data.spec import cache

    for role in (sdm.TEXT_ROLE, sdm.ANCHOR_ROLE, sdm.DEV_ROLE):
        cache.fill_role_cache(spec, role, str(tmp_path), workers=2, stream_factory=_stream, group_loader=_groups, validate_spec=False)


def test_spec_cache_end_to_end_training_with_context_morph_matches_the_direct_run(tmp_path):
    spec = _spec()
    _fill(tmp_path / "cache", spec)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    with open(gold_dir / "deu_Latn.jsonl", "w", encoding="utf-8") as f:
        for w in ("lorem", "ipsum", "dolor", "doc", "lorems", "ipsums", "dolors", "docs"):
            f.write(json.dumps({"word": w, "morphs": [w[:2], w[2:]], "source": "s"}) + "\n")
    losses = {}
    for name, opts in (("direct", {}), ("cached", {"spec_cache_dir": str(tmp_path / "cache")})):
        o = sdm.SpecOptions(data_spec="x.yml", step_sequences=12, **opts)
        data = sdm.build_spec_data(spec, o, 8, 0, loader_kwargs={"stream_factory": _stream, "group_loader": _groups})
        cfg = _cfg(output_dir=str(tmp_path / f"{name}.pt"), lambda_morph=1.0, morph_mode="context", morphology_gold_dir=str(gold_dir),
                   morph_holdout_frac=0.25, max_eval_samples=2, max_morphology_words=5, run_name=name)
        trainer = fanta_train.FantaTrainer(cfg, data.anchor_groups, eval_groups=data.dev_groups, spec_data=data)
        _, _, _, loss_trace, _ = trainer.train()
        losses[name] = loss_trace
    assert losses["direct"] == losses["cached"] and len(losses["direct"]) > 0
    side = json.loads((tmp_path / "cached.pt.provenance.json").read_text())
    assert side["data_cache"]["dir"] == str(tmp_path / "cache") and side["data_cache"]["roles"][sdm.TEXT_ROLE]["key_sha256"]
    assert "data_cache" not in json.loads((tmp_path / "direct.pt.provenance.json").read_text())


def test_fairness_all_anchor_langs_end_to_end_step_adds_the_key_and_records_it(tmp_path):
    results = {}
    for name, on in (("off", False), ("on", True)):
        data = _data(step_sequences=12, fairness_all_anchor_langs=on, fairness_min_anchor_groups=3)
        cfg = _cfg(output_dir=str(tmp_path / f"{name}.pt"), anchor_lang="en", max_eval_samples=2, run_name=name)
        fanta_train.FantaTrainer(cfg, data.anchor_groups, eval_groups=data.dev_groups, spec_data=data).train()
        results[name] = json.loads((tmp_path / f"{name}.pt.provenance.json").read_text())
    assert results["off"]["keys"]["fairness_keys"] == ["de", "en", "sw"] and "fairness_all_anchor_langs" not in results["off"]["keys"]
    keys = results["on"]["keys"]
    assert keys["fairness_keys"] == ["arz", "de", "en", "sw"] and keys["num_fairness_keys"] == 4 and keys["fairness_all_anchor_langs"] is True
    assert keys["fairness_excluded_no_target"] == {} and results["on"]["spec_options"]["fairness_all_anchor_langs"] is True
    assert set(results["on"]["config"]) >= {"dim"}
