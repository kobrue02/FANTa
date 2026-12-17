"""Extract the FANTA lookup vocab from the spec's `vocab_harvest` role with a fixed FANTA checkpoint."""

import argparse
import os
import pickle
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from common.wandb_utils import tracking
from common.utils import vocab
from common.utils import atomic_io
from common.utils.run_info import PROVENANCE_SUFFIX
from common.wandb_utils import run_logging as wandb_logging
from common.data.spec import catalog, loader
from common.data.spec.checks import validate
from common.data.spec.schema import DataSpec, load_spec, spec_hash

DEFAULT_ROLE = "vocab_harvest"
DEFAULT_VOCAB_OUT = "vocab_out/fanta_vocab_mixspec_128k.json"
DEFAULT_VOCAB_STATS_OUT = "vocab_out/fanta_vocab_mixspec_128k_stats.json"
DEFAULT_TOKEN_FREQ_CACHE = "vocab_out/fanta_token_freq_mixspec.pkl"


def role_languages(spec: DataSpec, role: str) -> list[str]:
    """Sorted union of the languages of the role's stream parts (what `--langs all` means)."""
    langs: set[str] = set()
    for owner, part in spec.resolved_parts(role):
        source = spec.corpora[part.corpus].source  # type: ignore[index]
        if catalog.source_info(source).kind == "stream":
            langs.update(catalog.expand_languages(part.languages, source) or ())
    return sorted(langs)


def language_sample(
    spec: DataSpec, role: str, lang: str, stream_factory: loader.StreamFactory | None = None, cache_dir: str | None = None,
    require_cache: bool = False,
) -> dict[str, Any]:
    """Return the docs and per-part ranges of one language under the role, cached in cache_dir.

    Args:
        require_cache: Raise FileNotFoundError instead of streaming on a cache miss.
    """
    path = os.path.join(cache_dir, f"{spec_hash(spec)[:12]}_{role}_{lang}.pkl") if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    if require_cache:
        raise FileNotFoundError(f"harvest cache missing: {path} (fill it first: python -m scripts.data_prep.extract_fanta_vocab "
                                f"--spec ... --cache-dir {cache_dir} --cache-only)")
    report = loader.LoadReport(role, spec_hash(spec))
    docs: list[str] = []
    sources: dict[str, str] = {}
    for item in loader.iter_role(spec, role, [lang], order="by_language", stream_factory=stream_factory, report=report,
                                 validate_spec=False):
        docs.append(item.group[lang])
        sources[item.part] = item.source
    parts = {part: {"source": sources[part], "docs": report.items[part], "bytes": report.bytes[part][lang],
                    "range": report.ranges.get(part, {}).get(lang)} for part in report.items}
    out = {"docs": docs, "parts": parts}
    if path:
        os.makedirs(cache_dir, exist_ok=True)  # type: ignore[arg-type]
        atomic_io.write_pickle(path, out)
    return out


def harvest_token_freq(
    model: Any, samples: Iterator[tuple[str, dict[str, Any]]], batch_size: int, device: str,
    tokenize_fn: Callable[..., Any] | None = None,
) -> tuple[vocab.TokenFreqByLang, dict[str, dict[str, Any]]]:
    """Return ({lang: Counter[bytes]} of induced spans, {lang: extraction stats})."""
    import torch

    if tokenize_fn is None:
        from systems.tokenization.fanta import induction

        tokenize_fn = induction.induce_spans_batch
    token_freq: vocab.TokenFreqByLang = {}
    stats: dict[str, dict[str, Any]] = {}
    for i, (lang, sample) in enumerate(samples):
        docs = sample["docs"]
        if not docs:
            print(f"[{i + 1}] {lang}: no documents in the role, skipping")
            continue
        counter: Counter[bytes] = Counter()
        with torch.no_grad():
            for start in range(0, len(docs), batch_size):
                for spans in tokenize_fn(model, docs[start : start + batch_size], device=device):
                    counter.update(spans)
        token_freq[lang] = counter
        stats[lang] = {"docs": len(docs), "bytes": sum(len(d.encode("utf-8")) for d in docs), "parts": sample["parts"],
                       "distinct_spans": len(counter), "span_occurrences": sum(counter.values())}
        print(f"[{i + 1}] {lang}: {len(docs):,} docs, {len(counter):,} distinct spans, {sum(counter.values()):,} occurrences", flush=True)
    return token_freq, stats


def harvest_provenance(
    spec: DataSpec, role: str, lang_stats: Mapping[str, Mapping[str, Any]], entries: list[Any], args: argparse.Namespace,
    run: tracking.Run | None, token_freq_from: str | None,
) -> dict[str, Any]:
    """The sidecar payload: what was extracted and how the vocab was chosen."""
    per_source: dict[str, dict[str, int]] = {}
    for st in lang_stats.values():
        for p in st["parts"].values():
            s = per_source.setdefault(p["source"], {"docs": 0, "bytes": 0, "languages": 0})
            s["docs"] += p["docs"]
            s["bytes"] += p["bytes"]
            s["languages"] += 1
    return {
        "final/data_docs": sum(p["docs"] for p in per_source.values()), "final/data_bytes": sum(p["bytes"] for p in per_source.values()),
        "final/data_languages": len(lang_stats),
        "kind": "vocab_harvest", "spec_role": role, "vocab_size": args.vocab_size, "num_entries": len(entries),
        "min_per_lang": args.min_per_lang, "checkpoint": args.checkpoint, "token_freq_loaded_from": token_freq_from,
        "num_languages": len(lang_stats), "per_language": dict(lang_stats), "per_source": per_source,
        "argv": list(sys.argv), "seed": spec.role(role).seed,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract the FANTA lookup vocabulary with a fixed checkpoint.")
    p.add_argument("--spec", required=True, help="Data spec with a vocab_harvest role.")
    p.add_argument("--role", default=DEFAULT_ROLE)
    p.add_argument("--checkpoint", default=None, help="FANTA checkpoint (not needed with --cache-only or --load-token-freq).")
    p.add_argument("--langs", default="all", help="'all' or comma-separated canonical keys.")
    p.add_argument("--cache-dir", default=None, help="Sample cache shared across checkpoints.")
    p.add_argument("--cache-only", action="store_true", help="Only fill --cache-dir and exit.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--vocab-size", type=int, default=128000)
    p.add_argument("--min-per-lang", type=int, default=None, help="Default: vocab size / number of languages.")
    p.add_argument("--vocab-out", default=DEFAULT_VOCAB_OUT)
    p.add_argument("--vocab-stats-out", default=DEFAULT_VOCAB_STATS_OUT)
    p.add_argument("--vocab-preview", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-token-freq", default=DEFAULT_TOKEN_FREQ_CACHE, help="'' disables.")
    p.add_argument("--load-token-freq", default=None, help="Reuse a --save-token-freq pickle and skip the GPU pass.")
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--run-name", default=None)
    wandb_logging.add_wandb_args(p)
    return p


def _log_run(run: tracking.Run, lang_stats: Mapping[str, Mapping[str, Any]], prov: Mapping[str, Any], args: argparse.Namespace) -> None:
    tracking.log_artifact_refs(run, tokenizer_checkpoint=args.checkpoint, vocab_json=args.vocab_out or None)
    if not run.enabled:
        return
    import wandb

    rows = [[lang, st["docs"], st["bytes"], st["distinct_spans"], st["span_occurrences"]] for lang, st in sorted(lang_stats.items())]
    flat = {f"per_source/{s}/{k}": v for s, c in prov["per_source"].items() for k, v in c.items()}
    run.log({k: prov[k] for k in ("final/data_docs", "final/data_bytes", "final/data_languages")})
    run.log({"num_languages": prov["num_languages"], "num_entries": prov["num_entries"], **flat,
             "per_language": wandb.Table(columns=["lang", "docs", "bytes", "distinct_spans", "span_occurrences"], data=rows)})
    run.set_final({"num_languages": prov["num_languages"], "num_entries": prov["num_entries"], "vocab_size": args.vocab_size,
                   "min_per_lang": args.min_per_lang, **{f"{s}_{k}": v for s, c in prov["per_source"].items() for k, v in c.items() if isinstance(v, (int, float))}})


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    wandb_logging.apply_wandb_args(args)
    spec = load_spec(args.spec)
    validate(spec).raise_if_errors()
    if args.role not in spec.roles:
        raise SystemExit(f"spec {spec.name!r} has no role {args.role!r}")
    langs = role_languages(spec, args.role) if args.langs == "all" else [x.strip() for x in args.langs.split(",") if x.strip()]
    samples = ((lang, language_sample(spec, args.role, lang, cache_dir=args.cache_dir)) for lang in langs)
    if args.cache_only:
        if not args.cache_dir:
            raise SystemExit("--cache-only needs --cache-dir")
        for i, (lang, s) in enumerate(samples):
            print(f"[{i + 1}/{len(langs)}] {lang}: {len(s['docs']):,} documents cached", flush=True)
        return
    run = tracking.init_run(
        "harvest", {**{k: v for k, v in vars(args).items()}, "langs": langs}, key=args.run_name or spec.name, spec=spec,
        spec_role=args.role, project=args.wandb_project, name=args.run_name, use_wandb=args.use_wandb)
    try:
        lang_stats: dict[str, dict[str, Any]] = {}
        if args.load_token_freq:
            print(f"loading cached token_freq from {args.load_token_freq} (no checkpoint, no GPU pass)")
            with open(args.load_token_freq, "rb") as f:
                token_freq = pickle.load(f)
            lang_stats = {lang: {"docs": 0, "bytes": 0, "parts": {}, "distinct_spans": len(c), "span_occurrences": sum(c.values())}
                          for lang, c in token_freq.items()}
        else:
            if not args.checkpoint:
                raise SystemExit("--checkpoint is required (unless --load-token-freq / --cache-only)")
            from systems.tokenization.fanta import inference

            print(f"loading fanta checkpoint {args.checkpoint} on {args.device} (frozen, inference only) ...")
            model = inference.load_checkpoint(args.checkpoint, device=args.device)
            token_freq, lang_stats = harvest_token_freq(model, samples, args.batch_size, args.device)
            if args.save_token_freq:
                with open(args.save_token_freq, "wb") as f:
                    pickle.dump(token_freq, f)
                print(f"cached token_freq to {args.save_token_freq} (reuse via --load-token-freq for a different --vocab-size)")
        min_per_lang = args.min_per_lang if args.min_per_lang is not None else (args.vocab_size // len(token_freq) if token_freq else 0)
        args.min_per_lang = min_per_lang
        print(f"\n{len(token_freq)} languages contributed spans; min_per_lang floor = {min_per_lang:,}")
        entries = vocab.report_and_save_vocab(token_freq, args.vocab_size, args.vocab_out, args.vocab_stats_out,
                                              args.vocab_preview, min_per_lang=min_per_lang)
        prov = harvest_provenance(spec, args.role, lang_stats, entries, args, run, args.load_token_freq)
        if args.vocab_out:
            tracking.write_result_json(
                args.vocab_out + PROVENANCE_SUFFIX, {"vocab_json": args.vocab_out, "vocab_stats_json": args.vocab_stats_out, "harvest": prov},
                tracking.result_provenance(spec, args.role, checkpoint=args.checkpoint, vocab_json=args.vocab_out, run=run), run)
            print(f"wrote {args.vocab_out + PROVENANCE_SUFFIX}")
        _log_run(run, lang_stats, prov, args)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
