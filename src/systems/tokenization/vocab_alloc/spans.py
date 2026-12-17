"""Tokenizes the eval text once and caches span counts (GPU job of vs_sweep)."""

import argparse
import os
import sys
import time

from common.utils import atomic_io
from common.utils.run_info import PROVENANCE_SUFFIX
from systems.tokenization.vocab_alloc import origin, spans_cache



def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tokenize the tokenizer-eval text once and cache the span counts.")
    p.add_argument("--checkpoint", required=True, help="FANTA tokenizer checkpoint.")
    p.add_argument("--spec", required=True, help="Data spec with the tokenizer_eval role.")
    p.add_argument("--eval-parts", default="bouquet_test,flores_devtest,mix_heldout")
    p.add_argument("--spec-cache-dir", default=os.environ.get("SPEC_CACHE_DIR", ""), help="Eval cache (default: env SPEC_CACHE_DIR).")
    p.add_argument("--spec-cache-fallback", action="store_true", default=os.environ.get("SPEC_CACHE_FALLBACK", "") in ("1", "true"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True, help="Span-count cache (pickle).")
    return p


def run(induce, corpora, args: argparse.Namespace, spec_path: str) -> dict:
    t0 = time.time()
    cache = spans_cache.collect(induce, corpora)
    mismatch = [(p, lang) for p, ents in [("mix_heldout", cache["heldout"]), *cache["parallel"].items()] for lang, e in ents.items() if e["span_bytes"] != e["bytes"]]
    atomic_io.write_pickle(args.out, cache, tmp_suffix=".tmp")
    body = {"kind": "vs_fanta_spans", "checkpoint": origin.file_identity(args.checkpoint), "spec": origin.spec_identity(spec_path), "eval_parts": args.eval_parts.split(","),
            "num_groups": None, "cache": origin.file_identity(args.out),
            **({"data_cache": args.data_cache} if getattr(args, "data_cache", None) else {}),
            "languages": {"mix_heldout": len(cache["heldout"]), **{p: len(e) for p, e in cache["parallel"].items()}},
            "tokens": {"mix_heldout": sum(e["tokens"] for e in cache["heldout"].values()), **{p: sum(x["tokens"] for x in e.values()) for p, e in cache["parallel"].items()}},
            "spans_partition_bytes": not mismatch, "partition_mismatches": mismatch[:20], "seconds": round(time.time() - t0, 1), "argv": list(sys.argv),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    origin.write_json(args.out + PROVENANCE_SUFFIX, body)
    return body


def main(argv: list[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)
    from common.data.spec import load_spec
    from common.eval import spec_eval
    from systems.tokenization.fanta import induction, inference

    spec = load_spec(args.spec)
    corpora = spec_eval.load_eval_corpora(spec, [p for p in args.eval_parts.split(",") if p], num_groups=None,
                                          spec_cache_dir=args.spec_cache_dir, spec_cache_fallback=args.spec_cache_fallback)
    args.data_cache = corpora.data_cache
    model = inference.load_checkpoint(args.checkpoint, device=args.device)
    body = run(lambda raw: induction.induce_spans(model, raw, args.device), corpora, args, args.spec)
    print(f"cached spans of {sum(body['languages'].values())} (part, language) entries to {args.out}")
    return body


if __name__ == "__main__":
    main()
