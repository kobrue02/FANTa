"""A tiny data spec and fake document stream."""

from common.data.spec import schema


def _fake_stream(source, lang):
    n = {"de": 40, "fr": 40, "en": 40, "af": 12}.get(lang, 0)
    if source == "opus100":
        return iter({} if i % 7 == 3 else {"en": f"E{i}", lang: f"{lang}-pair{i}"} for i in range(n))
    return iter({lang: f"{source}:{lang}:{i}:" + "x" * 10} for i in range(n))


def _spec(mutate=None) -> schema.DataSpec:
    d = {
        "name": "tiny",
        "corpora": {"fw2": {"source": "fineweb2"}, "edu": {"source": "fineweb_edu_en"}, "opus_pairs": {"source": "opus100"},
                    "oldi": {"source": "oldi_seed"}, "bq": {"source": "bouquet"}, "smol": {"source": "smol"}},
        "roles": {
            "heldout": {"caps": {"docs_per_language": 3}, "parts": [
                {"name": "web", "corpus": "fw2", "languages": ["de", "fr"], "split": {"hf_split": "train", "start": 0, "stop": 3}},
                {"name": "en", "corpus": "edu", "languages": ["en"], "split": {"hf_split": "train", "start": 0, "stop": 3}}]},
            "tokenizer_train_text": {"sampling": {"anchor_fraction": 0.3}, "caps": {"max_doc_bytes": 12}, "parts": [
                {"name": "web", "corpus": "fw2", "languages": ["de", "fr"], "caps": {"docs_per_language": 4}, "split": {"hf_split": "train", "start": 3, "stop": 20}}]},
            "tokenizer_train_anchor": {"parts": [
                {"name": "oldi", "corpus": "oldi", "languages": "@all", "split": {"hf_split": "seed"}},
                {"name": "opus", "corpus": "opus_pairs", "languages": ["af"], "caps": {"docs_per_language": 3}, "split": {"hf_split": "train", "start": 4, "stop": 12}}]},
            "tokenizer_eval": {"parts": [{"name": "bq", "corpus": "bq", "languages": ["en", "sw", "zh"], "split": {"hf_split": "test"}},
                                          {"name": "mix_heldout", "ref_role": "heldout"}]},
            "vocab_harvest": {"plan": {"path": "${PLAN_PATH}"}, "caps": {"plan_fraction": 0.5, "min_bytes_per_language": 40},
                              "parts": [{"name": "web", "corpus": "fw2", "languages": ["de", "fr"], "split": {"hf_split": "train", "start": 3}}]},
        },
    }
    if mutate:
        mutate(d)
    return schema.spec_from_dict(d)
