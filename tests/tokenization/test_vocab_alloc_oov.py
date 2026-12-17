"""The cached-span OOV job matches the full tokenizer evaluation."""

import argparse
import json
import os
import pickle

import pytest
import torch

from common.utils import vocab
from common.eval import cross_tokenizer, spec_eval
from systems.tokenization.manta.model import MantaModel
from systems.tokenization.manta.induction import induce_spans
from systems.tokenization.vocab_alloc import allocate, names, oov, origin, spans


SPEC = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "data", "mix_mid.yml")

LANGS = {"eng_Latn": "the quick brown fox jumps over the lazy dog and the dog barks", "deu_Latn": "der schnelle braune fuchs springt ueber den faulen hund",
         "kan_Knda": "ಕನ್ನಡ ಭಾಷೆ ಸುಂದರವಾಗಿದೆ ಇದು ಒಂದು ಸಿದ್ಧೆ"}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = MantaModel(dim=16, window=4, num_frontier_layers=1, num_frontier_heads=2, block_hidden_size=16, num_block_layers=1)
    m.eval()
    return m


@pytest.fixture(scope="module")
def corpora():
    docs = {lang: [f"{t} {i}" for i in range(6) for t in (text, text[::-1][:30], text.upper())] for lang, text in LANGS.items()}
    parallel = {"bouquet_test": [{lang: text for lang, text in LANGS.items()}, {lang: text[:25] for lang, text in LANGS.items()}],
                "flores_devtest": [{"eng_Latn": LANGS["eng_Latn"], "deu_Latn": LANGS["deu_Latn"]}]}
    return spec_eval.EvalCorpora(parallel=parallel, docs=docs, parts=["bouquet_test", "flores_devtest", "mix_heldout"])


def induce_for(model):
    def induce(raw: bytes) -> list[bytes]:
        return induce_spans(model, raw, "cpu")
    return induce


def vocab_files(cache, tmp_path):
    tf = {lang: e["counts"] for lang, e in cache["heldout"].items()}
    out = {}
    for v, al in ((5, "unconstrained"), (12, "equal_share"), (30, "fair")):
        path = tmp_path / f"{names.cell_stem('fanta', v, al)}.json"
        vocab.save_vocab_json(allocate.allocate(tf, v, al), str(path))
        out[(v, al)] = str(path)
    return out


def reference(model, corpora, vocab_json, vocab_size=1000):
    args = argparse.Namespace(vocab_size=vocab_size, vocab_json=vocab_json)
    return cross_tokenizer._evaluate_spec_parts({lang: induce_for(model) for lang in LANGS}, corpora, args, "eng_Latn", "fanta")


def test_gpu_and_cpu_jobs_end_to_end_with_provenance(model, corpora, tmp_path):
    ckpt = tmp_path / "seg.pt"
    ckpt.write_bytes(b"weights")
    cache_path = tmp_path / "spans.pkl"
    args = spans.build_arg_parser().parse_args(["--checkpoint", str(ckpt), "--spec", SPEC, "--out", str(cache_path)])
    body = spans.run(induce_for(model), corpora, args, SPEC)
    assert body["checkpoint"]["sha256"] == origin.sha256_file(str(ckpt)) and body["spec"]["hash"] and body["spans_partition_bytes"] is True
    assert body["eval_parts"] == ["bouquet_test", "flores_devtest", "mix_heldout"] and body["languages"]["mix_heldout"] == 3
    prov = json.load(open(str(cache_path) + ".provenance.json"))
    assert prov["cache"]["sha256"] == origin.sha256_file(str(cache_path))
    vdir = tmp_path / "v"
    vdir.mkdir()
    files = vocab_files(pickle.load(open(cache_path, "rb")), vdir)
    out_dir = tmp_path / "o"
    for (v, al), path in files.items():
        written = oov.main(["--spans", str(cache_path), "--vocab-dir", str(vdir), "--sizes", str(v), "--allocations", al, "--out-dir", str(out_dir)])
        res = json.load(open(written[0]))
        key = next(k for k in res if not k.startswith("_"))
        ref = reference(model, corpora, path)["eval_parts"]["mix_heldout"]
        assert res[key]["eval_parts"]["mix_heldout"] == json.loads(json.dumps(ref))
        side = json.load(open(written[0] + ".provenance.json"))
        assert side["spans_cache"]["sha256"] == origin.sha256_file(str(cache_path)) and side["vocab"]["sha256"] == origin.sha256_file(path)
        assert side["allocation"] == al and side["vocab_size_requested"] == v and side["spans_provenance"]["checkpoint"]["sha256"]
        assert set(res[key]["oov_parts"]) == {"bouquet_test", "flores_devtest"}
