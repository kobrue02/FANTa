"""Measure a tokenizer's bytes/token per language on the mix's own text, for plan.py's byte budget."""

import argparse
import itertools
import json

from common.utils import bytes_utils
from common.data.sources import corpora
from common.data.mix.definition import english_source
from systems.pretraining import tokenizer_adapter

LANGS = "all"
N_DOCS = 300


def sample_docs(lang: str, n_docs: int, max_doc_bytes: int) -> list[str]:
    source = english_source(lang)
    docs = []
    for group in itertools.islice(corpora.stream_groups(source, langs=[lang]), n_docs):
        text, _ = bytes_utils.truncate_to_max_bytes(group[lang], max_doc_bytes)
        docs.append(text)
    return docs


def count_tokens(adapter: tokenizer_adapter.TokenizerAdapter, docs: list[str], lang: str, batch: int = 16) -> int:
    """Tokens the prep would write for these documents, one eos per document included."""
    total = len(docs)
    for i in range(0, len(docs), batch):
        chunk = docs[i : i + batch]
        if adapter.oov_bytes_cap:
            total += sum(len(ids) for ids, _ in adapter.encode_batch_with_oov(chunk, [lang] * len(chunk)))
        else:
            total += sum(len(ids) for ids in adapter.encode_batch(chunk, [lang] * len(chunk)))
    return total


def calibrate(adapter: tokenizer_adapter.TokenizerAdapter, langs: list[str], n_docs: int, max_doc_bytes: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, lang in enumerate(langs):
        docs = sample_docs(lang, n_docs, max_doc_bytes)
        if not docs:
            print(f"[{i + 1}/{len(langs)}] {lang}: no documents")
            continue
        n_bytes = sum(len(d.encode("utf-8")) for d in docs)
        out[lang] = n_bytes / count_tokens(adapter, docs, lang)
        print(f"[{i + 1}/{len(langs)}] {lang}: {out[lang]:.2f} bytes/token over {len(docs)} documents", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Measure bytes per token per language on the text of the mix.")
    p.add_argument("--system", choices=["bpe", "fanta"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocab-json", default=None)
    p.add_argument("--oov-bytes-cap", type=int, default=0, help="FANTA byte-fallback cap, as in the prep.")
    p.add_argument("--max-doc-bytes", type=int, default=4096)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    langs = (["en"] + corpora.default_langs("fineweb2")) if LANGS == "all" else LANGS.split(",")
    adapter = tokenizer_adapter.TokenizerAdapter.load(
        args.system, args.checkpoint, vocab_json_path=args.vocab_json, device=args.device,
        num_hash_buckets=1 if args.oov_bytes_cap else 0, oov_bytes_cap=args.oov_bytes_cap)
    result = calibrate(adapter, langs, N_DOCS, args.max_doc_bytes)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
