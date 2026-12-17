"""Shared cross-tokenizer held-out evaluation over BOUQuET dev or another data source."""

import argparse
import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

from common.utils import config_file
from common.eval import eval_output
from common.eval import metrics
from common.eval import morph_protocol
from common.eval import spec_eval
from common.eval import parity
from common.eval import reporting
from common.eval import stability

EvalGroup = dict[str, str | bytes]
InduceSpansFnByLang = dict[str, Callable[[bytes], list[bytes]]]


def evaluate_on_groups(
    induce_spans_fn_by_lang: InduceSpansFnByLang,
    eval_groups: list[EvalGroup],
    anchor_lang: str = "en",
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Score induced spans on eval groups with token-parity disparity, skipping languages without an induce function."""
    token_freq: dict[str, Counter[bytes]] = defaultdict(Counter)
    compressions_by_lang = defaultdict(list)
    word_counts: dict[str, int] = defaultdict(int)
    paired_anchor_counts = defaultdict(list)
    paired_lang_counts = defaultdict(list)
    anchor_found = False

    for group in eval_groups:
        num_tokens_this_group = {}
        for lang, text in group.items():
            induce_fn = induce_spans_fn_by_lang.get(lang)
            if induce_fn is None:
                continue
            raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
            spans = induce_fn(raw)
            token_freq[lang].update(spans)
            compressions_by_lang[lang].append(metrics.compression_rate(len(raw), len(spans)))
            word_counts[lang] += reporting.word_count(text)
            num_tokens_this_group[lang] = len(spans)

        anchor_key = parity._find_anchor_key(num_tokens_this_group, anchor_lang)
        if anchor_key is not None:
            anchor_found = True
            anchor_count = num_tokens_this_group[anchor_key]
            for lang, count in num_tokens_this_group.items():
                paired_anchor_counts[lang].append(anchor_count)
                paired_lang_counts[lang].append(count)

    renyi = {
        lang: metrics.renyi_efficiency(list(c.values()), vocab_size=vocab_size)
        for lang, c in token_freq.items() if c
    }
    per_lang_compression = {
        lang: float(np.mean(vals)) for lang, vals in compressions_by_lang.items()
    }
    avg_compression = (
        float(np.mean(list(per_lang_compression.values())))
        if per_lang_compression
        else 0.0
    )
    fertility_by_lang = {
        lang: metrics.fertility(sum(counter.values()), word_counts.get(lang, 0))
        for lang, counter in token_freq.items()
    }
    token_parity_anchor = anchor_lang if anchor_found else next(iter(token_freq), anchor_lang)
    token_parity = {}
    for lang in token_freq:
        a_counts = paired_anchor_counts.get(lang, [])
        l_counts = paired_lang_counts.get(lang, [])
        if a_counts and sum(a_counts) > 0:
            token_parity[lang] = (sum(l_counts) / len(l_counts)) / (sum(a_counts) / len(a_counts))
        else:
            token_parity[lang] = 1.0
    token_parity_gm, token_parity_spread = parity.anchor_invariant_parity(token_parity)
    gini = metrics.gini_coefficient(list(token_parity.values())) if token_parity else 0.0
    return {
        "token_freq": token_freq,
        "renyi": renyi,
        "gini": gini,
        "per_lang_compression": per_lang_compression,
        "avg_compression": avg_compression,
        "fertility": fertility_by_lang,
        "token_parity": token_parity,
        "token_parity_anchor": token_parity_anchor,
        "token_parity_gm": token_parity_gm,
        "token_parity_spread": token_parity_spread,
    }


def evaluate_on_indigenous_panel(
    induce_spans_fn_by_lang: InduceSpansFnByLang, eval_groups: list[EvalGroup], vocab_size: int | None = None
) -> dict[str, Any]:
    """Evaluate the mixed-anchor Indigenous panel pairs."""
    from common.data.indigenous import panel as indigenous_panel

    known_anchors = {meta["anchor"] for meta in indigenous_panel.PAIRS.values()}
    groups_by_anchor = defaultdict(list)
    for group in eval_groups:
        anchors_present = known_anchors & set(group)
        if not anchors_present:
            raise ValueError(
                f"indigenous_panel group has none of this panel's known anchor languages "
                f"({sorted(known_anchors)}) as a key: {sorted(group)}; see "
                "common.data.indigenous.panel.PAIRS"
            )
        for anchor in anchors_present:
            groups_by_anchor[anchor].append(group)

    combined = evaluate_on_groups(induce_spans_fn_by_lang, eval_groups, vocab_size=vocab_size)
    for key in ("token_parity", "token_parity_anchor", "token_parity_gm", "token_parity_spread", "gini"):
        combined.pop(key, None)

    token_parity_by_anchor = {
        anchor: evaluate_on_groups(induce_spans_fn_by_lang, anchor_groups, anchor_lang=anchor, vocab_size=vocab_size)
        for anchor, anchor_groups in groups_by_anchor.items()
    }

    fertility_vals = [v for v in combined["fertility"].values() if v > 0]
    compression_vals = [v for v in combined["per_lang_compression"].values() if v > 0]
    morphology_spread = {
        "fertility_spread": (max(fertility_vals) / min(fertility_vals)) if fertility_vals else 1.0,
        "compression_spread": (max(compression_vals) / min(compression_vals)) if compression_vals else 1.0,
    }

    return {
        "combined": combined,
        "token_parity_by_anchor": token_parity_by_anchor,
        "morphology_spread": morphology_spread,
    }


def report_indigenous_panel_eval(results: dict[str, Any], label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}indigenous_panel evaluation (mixed-anchor; see evaluate_on_indigenous_panel's own docstring):")
    print(
        f"  panel-wide fertility_spread={results['morphology_spread']['fertility_spread']:.3f}  "
        f"compression_spread={results['morphology_spread']['compression_spread']:.3f}"
    )
    combined = results["combined"]
    print(f"  avg_compression={combined['avg_compression']:.2f}")
    print("  per-language compression / renyi efficiency / fertility (anchor-free, comparable across the whole panel):")
    for lang in sorted(combined["renyi"]):
        print(
            f"    {lang}: compression={combined['per_lang_compression'].get(lang, 0.0):.2f}  "
            f"renyi={combined['renyi'][lang]:.4f}  "
            f"fertility={combined['fertility'].get(lang, 0.0):.2f}"
        )
    # Parity values are only comparable within one anchor.
    for anchor, anchor_results in sorted(results["token_parity_by_anchor"].items()):
        print(f"  token_parity vs anchor={anchor!r} (only comparable within this anchor's own languages):")
        print(f"    gini={anchor_results['gini']:.4f}")
        token_parity = anchor_results["token_parity"]
        token_parity_gm = anchor_results["token_parity_gm"]
        for lang in sorted(token_parity):
            if lang == anchor:
                continue
            print(
                f"    {lang}: token_parity={token_parity[lang]:.3f}  "
                f"token_parity_gm={token_parity_gm.get(lang, 1.0):.3f}"
            )


def report_eval(results: dict[str, Any], label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}held-out evaluation:")
    print(f"  avg_compression={results['avg_compression']:.2f}  gini={results['gini']:.4f}")
    if "token_parity_spread" in results:
        print(f"  token_parity_spread (anchor-invariant, max/min across languages)={results['token_parity_spread']:.3f}")
    anchor = results.get("token_parity_anchor", "eng")
    print(
        f"  per-language compression / renyi efficiency / fertility / token parity vs "
        f"{anchor}=1.0 / anchor-invariant token parity vs the geometric mean=1.0:"
    )
    token_parity = results.get("token_parity", {})
    token_parity_gm = results.get("token_parity_gm", {})
    for lang in sorted(results["renyi"]):
        print(
            f"    {lang}: compression={results['per_lang_compression'].get(lang, 0.0):.2f}  "
            f"renyi={results['renyi'][lang]:.4f}  "
            f"fertility={results['fertility'].get(lang, 0.0):.2f}  "
            f"token_parity={token_parity.get(lang, 1.0):.3f}  "
            f"token_parity_gm={token_parity_gm.get(lang, 1.0):.3f}"
        )


def sample_eval_groups(eval_groups: list[EvalGroup], max_eval_samples: int, seed: int = 0) -> list[EvalGroup]:
    """Return a random sample of at most `max_eval_samples` groups (0 keeps all)."""
    if not max_eval_samples or len(eval_groups) <= max_eval_samples:
        return eval_groups
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(eval_groups), size=max_eval_samples, replace=False)
    return [eval_groups[i] for i in idx]


def eval_wandb_log_dict(results: dict[str, Any], prefix: str = "eval") -> dict[str, Any]:
    """Flatten an `evaluate_on_groups` result for `wandb.log`."""
    log_dict = {
        f"{prefix}/avg_compression": results["avg_compression"],
        f"{prefix}/gini": results["gini"],
    }
    if "token_parity_spread" in results:
        log_dict[f"{prefix}/token_parity_spread"] = results["token_parity_spread"]
    log_dict.update(
        {f"{prefix}/renyi/{lang}": v for lang, v in results["renyi"].items()}
    )
    log_dict.update(
        {
            f"{prefix}/compression/{lang}": v
            for lang, v in results["per_lang_compression"].items()
        }
    )
    log_dict.update(
        {f"{prefix}/fertility/{lang}": v for lang, v in results["fertility"].items()}
    )
    log_dict.update(
        {f"{prefix}/token_parity/{lang}": v for lang, v in results.get("token_parity", {}).items()}
    )
    log_dict.update(
        {f"{prefix}/token_parity_gm/{lang}": v for lang, v in results.get("token_parity_gm", {}).items()}
    )
    for lang, m in results.get("morphology", {}).items():
        log_dict[f"{prefix}/morphology_med/{lang}"] = m["med"]
        log_dict[f"{prefix}/morphology_consistency_f1/{lang}"] = m["consistency_f1"]
    return log_dict


_CARRIED_KEYS = ("morphology", "morphology_protocol", "morphscore", "eval_parts", "eval_info")


def strip_token_freq(results: dict[str, Any], is_indigenous_panel: bool) -> dict[str, Any]:
    """Drop the non-JSON-safe "token_freq" entries, including in panel sub-results."""
    if not is_indigenous_panel:
        return {k: v for k, v in results.items() if k != "token_freq"}
    stripped = {
        "combined": {k: v for k, v in results["combined"].items() if k != "token_freq"},
        "token_parity_by_anchor": {
            anchor: {k: v for k, v in anchor_results.items() if k != "token_freq"}
            for anchor, anchor_results in results["token_parity_by_anchor"].items()
        },
        "morphology_spread": results["morphology_spread"],
    }
    for key in _CARRIED_KEYS:
        if key in results:
            stripped[key] = results[key]
    return stripped


def indigenous_panel_wandb_log_dict(results: dict[str, Any], prefix: str = "eval") -> dict[str, Any]:
    """Flatten an `evaluate_on_indigenous_panel` result for `wandb.log`."""
    combined = results["combined"]
    log_dict = {
        f"{prefix}/avg_compression": combined["avg_compression"],
        **{f"{prefix}/renyi/{lang}": v for lang, v in combined["renyi"].items()},
        **{f"{prefix}/compression/{lang}": v for lang, v in combined["per_lang_compression"].items()},
        **{f"{prefix}/fertility/{lang}": v for lang, v in combined["fertility"].items()},
        **{f"{prefix}/morphology_spread/{k}": v for k, v in results["morphology_spread"].items()},
    }
    # Parity values are only comparable within one anchor.
    for anchor, anchor_results in results["token_parity_by_anchor"].items():
        log_dict[f"{prefix}/gini_vs_{anchor}"] = anchor_results["gini"]
        log_dict.update(
            {
                f"{prefix}/token_parity_vs_{anchor}/{lang}": v
                for lang, v in anchor_results["token_parity"].items()
                if lang != anchor
            }
        )
    for lang, m in results.get("morphology", {}).items():
        log_dict[f"{prefix}/morphology_med/{lang}"] = m["med"]
        log_dict[f"{prefix}/morphology_consistency_f1/{lang}"] = m["consistency_f1"]
    return log_dict


_EVAL_DATA_SOURCE_HELP = (
    "bouquet = DEV split (print only, refused with --output), bouquet_test = held-out split for reported numbers, "
    "spec = the data spec's tokenizer_eval role, indigenous_panel needs common.data.indigenous.prepare first"
)


def build_eval_arg_parser(
    system_label: str, checkpoint_help: str | None = None, eval_data_source_help: str | None = None
) -> argparse.ArgumentParser:
    """Build the argument parser shared by the tokenizer evaluate scripts."""
    parser = argparse.ArgumentParser(
        description=f"Evaluate a trained {system_label} checkpoint on held-out data."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help=checkpoint_help,
    )
    parser.add_argument(
        "--eval-data-source",
        choices=["bouquet", "bouquet_test", "synthetic", "indigenous_panel", "spec"],
        default="bouquet",
        help=eval_data_source_help or _EVAL_DATA_SOURCE_HELP,
    )
    add_spec_eval_args(parser)
    parser.add_argument(
        "--languages-file", type=str, default=None,
        help="restrict BOUQuET to the language codes in this file (e.g. src/common/data/keysets/bouquet_test_stems.txt)",
    )
    parser.add_argument(
        "--num-groups", type=int, default=None,
        help="cap on held-out groups scored (default: all)",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--morphology-gold-dir", type=str, default=None,
        help="gold segmentation directory (common.data.morphology.gold); adds a morphology block to the results",
    )
    add_morphology_protocol_args(parser)
    add_morphscore_args(parser)
    parser.add_argument(
        "--vocab-size", type=int, default=None,
        help="designed vocabulary size, normalizes Renyi efficiency (default: distinct tokens seen in the eval sample)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="write {result_key: results} JSON here (default: print only)",
    )
    parser.add_argument(
        "--result-key", type=str, default=None,
        help=f"key of this run's results in --output (default: {system_label!r})",
    )
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument(
        "--wandb-project", type=str, default=None,
        help="default: the tokenizer_eval project in common.wandb_utils.tracking",
    )
    parser.add_argument("--run-name", type=str, default="")
    return parser


def add_spec_eval_args(parser: argparse.ArgumentParser) -> None:
    """Add the flags used by --eval-data-source spec."""
    parser.add_argument("--spec", type=str, default=None, help="data spec YAML for --eval-data-source spec")
    parser.add_argument(
        "--eval-parts", type=str, default=",".join(spec_eval.DEFAULT_PARTS),
        help="comma-separated tokenizer_eval parts to score (default: all)",
    )
    parser.add_argument(
        "--vocab-json", type=str, default=None,
        help="FANTA vocab.json, for the OOV share in mix_heldout and the result origin",
    )
    parser.add_argument("--anchor-lang", type=str, default=None, help="parity anchor (default: en)")
    parser.add_argument("--spec-cache-dir", type=str, default=os.environ.get("SPEC_CACHE_DIR", ""),
                        help="cache of the tokenizer_eval parts (default: $SPEC_CACHE_DIR, empty = load directly)")
    parser.add_argument("--spec-cache-fallback", action="store_true", default=spec_eval.env_cache_fallback(),
                        help="load uncached parts directly instead of failing (default: env SPEC_CACHE_FALLBACK)")


def add_morphology_protocol_args(parser: argparse.ArgumentParser) -> None:
    """Add --morphology-protocol and the split override flags."""
    parser.add_argument(
        "--morphology-protocol", choices=list(morph_protocol.PROTOCOLS), default=morph_protocol.HELDOUT,
        help="heldout: only gold words the FANTA morph loss never trained on; legacy_all: all words, to reproduce old numbers",
    )
    parser.add_argument("--morph-holdout-frac", type=float, default=None, help="default: the checkpoint's, else 0.2")
    parser.add_argument("--morph-holdout-langs", type=str, default=None, help="comma-separated (default: the checkpoint's, else none)")


def add_morphscore_args(parser: argparse.ArgumentParser) -> None:
    """Add the opt-in MorphScore flags."""
    parser.add_argument("--morphscore", action="store_true",
                        help="also compute MorphScore; needs a gold dir")
    parser.add_argument("--morphscore-gold-dir", type=str, default=None, help="default: --morphology-gold-dir")
    parser.add_argument("--morphscore-protocol", choices=list(morph_protocol.PROTOCOLS), default=morph_protocol.HELDOUT,
                        help="as --morphology-protocol")
    parser.add_argument("--morphscore-sources", type=str, default="morphscore_ud",
                        help="comma-separated gold source tags, or 'all'")


def prepare_morphology_gold(args: argparse.Namespace, checkpoint: str | None, canonical: bool, *, gold_dir: str | None = None,
                            protocol: str | None = None, sources: list[str] | None = None) -> tuple[dict, dict[str, Any]]:
    """Return (gold words to score, protocol info), selecting on raw keys before canonicalising."""
    from common.data.morphology import gold as pmg

    gold = pmg.load_morphology_gold(gold_dir or args.morphology_gold_dir, sources=sources)
    langs = None if args.morph_holdout_langs is None else [x for x in args.morph_holdout_langs.split(",") if x]
    frac, langs, split_source = morph_protocol.resolve_split(checkpoint, args.morph_holdout_frac, langs)
    selected, info = morph_protocol.select_gold(gold, protocol or args.morphology_protocol, frac, langs)
    info["split_source"] = split_source
    if info.get("warning"):
        print(f"WARNING: {info['warning']}")
    if canonical:
        selected, info["key_report"] = morph_protocol.canonical_gold(selected)
        info["key_space"] = "canonical"
    else:
        info["key_space"] = "raw"
    return selected, info


def prepare_morphscore_gold(args: argparse.Namespace, checkpoint: str | None, canonical: bool) -> tuple[dict, dict[str, Any]]:
    """Return MorphScore's gold under its own source and protocol selection."""
    gold_dir = args.morphscore_gold_dir or args.morphology_gold_dir
    if not gold_dir:
        raise SystemExit("--morphscore needs --morphscore-gold-dir or --morphology-gold-dir")
    tags = None if args.morphscore_sources == "all" else [t for t in args.morphscore_sources.split(",") if t]
    gold, info = prepare_morphology_gold(args, checkpoint, canonical, gold_dir=gold_dir, protocol=args.morphscore_protocol, sources=tags)
    info["gold_dir"] = gold_dir
    info["source_tags"] = "all" if tags is None else tags
    return gold, info


def score_morphscore(induce_fn_by_lang: InduceSpansFnByLang, gold: dict, info: dict[str, Any]) -> dict[str, Any]:
    """Run MorphScore on the already-selected gold."""
    from common.eval import morphscore

    res = morphscore.evaluate_morphscore(induce_fn_by_lang, gold)
    res.update(sources=morphscore.sources_of(gold), protocol=info,
               languages_without_tokenizer=sorted(set(gold) - set(res["per_language"])))
    label = f"[{info['protocol']}]" + (" LEGACY" if info["protocol"] == morph_protocol.LEGACY_ALL else "")
    macro = res["macro_mean"]
    print(f"  morphscore {label}: {len(res['per_language'])} language(s), macro={'n/a' if macro is None else f'{macro:.3f}'}")
    for lang, m in sorted(res["per_language"].items()):
        score = "n/a" if m["morphscore"] is None else f"{m['morphscore']:.3f}"
        print(f"    {lang}: morphscore={score} kept={m['kept']} excluded={m['excluded_single_token']}")
    return res


def score_morphology(induce_fn_by_lang: InduceSpansFnByLang, gold: dict, info: dict[str, Any]) -> dict[str, Any]:
    """Score and print MED and Consistency F1 on the already-selected gold."""
    from common.eval import morphology

    results = morphology.evaluate_morphological_segmentation(induce_fn_by_lang, gold)
    info["languages_scored"] = sorted(results)
    info["languages_without_tokenizer"] = sorted(set(gold) - set(results))
    if results:
        print(f"  morphology [{info['protocol']}] (MED / Consistency F1): {len(results)} language(s) scored")
        for lang, m in sorted(results.items()):
            print(f"    {lang} [{m['source']}, n={m['n_words']}]: med={m['med']:.3f}  consistency_f1={m['consistency_f1']:.3f}")
    return results


def load_eval_groups(args: argparse.Namespace, synthetic_groups: list[EvalGroup] | None = None) -> list[EvalGroup]:
    """Load the eval groups selected by `args`, using `synthetic_groups` for synthetic data if given."""
    # The ignores below are list/dict value-type invariance, not real mismatches.
    if args.eval_data_source == "synthetic":
        if synthetic_groups is not None:
            return synthetic_groups[: args.num_groups] if args.num_groups else synthetic_groups
        from common.data.sources import synthetic

        return synthetic.make_synthetic_parallel_groups(args.num_groups or 40)  # type: ignore[return-value]
    if args.eval_data_source == "indigenous_panel":
        from common.data.sources import eval_sources

        groups = list(eval_sources.stream_indigenous_panel(config="all"))
        return groups[: args.num_groups] if args.num_groups else groups  # type: ignore[return-value]
    from common.data.sources import oldi_data

    loader = oldi_data.load_bouquet_test if args.eval_data_source == "bouquet_test" else oldi_data.load_bouquet_dev
    bouquet_groups = loader("all")
    if getattr(args, "languages_file", None):
        from common.data.languages import lang_codes

        keep = set(lang_codes.read_keyset(args.languages_file))
        bouquet_groups = [g2 for g2 in ({lang: text for lang, text in g.items() if lang in keep} for g in bouquet_groups) if g2]
    if args.num_groups:
        bouquet_groups = bouquet_groups[: args.num_groups]
    return bouquet_groups  # type: ignore[return-value]


def run_eval_cli(
    argv: list[str] | None,
    system_label: str,
    load_model: Callable[[str, str], Any],
    build_induce_fn_by_lang: Callable[[Any, dict[str, list[str | bytes]], argparse.Namespace], InduceSpansFnByLang],
    checkpoint_help: str | None = None,
    eval_data_source_help: str | None = None,
    synthetic_groups: list[EvalGroup] | None = None,
) -> dict[str, Any]:
    """Shared main() of the tokenizer evaluate scripts, returning the result dict."""
    args = config_file.parse_args_with_config(build_eval_arg_parser(system_label, checkpoint_help, eval_data_source_help), argv)
    spec_eval.check_reportable_source(args.eval_data_source, reporting=bool(args.output))
    model = load_model(args.checkpoint, args.device)

    spec = corpora = None
    is_spec = args.eval_data_source == "spec"
    if is_spec:
        if not args.spec:
            raise SystemExit("--eval-data-source spec needs --spec <configs/data/*.yml>")
        from common.data.spec import load_spec

        spec = load_spec(args.spec)
        corpora = spec_eval.load_eval_corpora(spec, [p for p in args.eval_parts.split(",") if p], num_groups=args.num_groups,
                                              spec_cache_dir=args.spec_cache_dir, spec_cache_fallback=args.spec_cache_fallback)
        eval_groups = [g for part in corpora.parallel.values() for g in part] + [{lang: d} for lang, ds in corpora.docs.items() for d in ds]
    else:
        eval_groups = load_eval_groups(args, synthetic_groups=synthetic_groups)
    run = eval_output.start_run(args.result_key or system_label, args, {
        "checkpoint": args.checkpoint, "eval_data_source": args.eval_data_source, "num_groups": args.num_groups,
        "eval_parts": args.eval_parts if is_spec else None, "morphology_protocol": args.morphology_protocol,
    }, spec=spec)
    print(f"checkpoint={args.checkpoint} eval_data_source={args.eval_data_source} groups={len(eval_groups)}")

    gold = morph_info = None
    if args.morphology_gold_dir:
        gold, morph_info = prepare_morphology_gold(args, args.checkpoint, canonical=is_spec)
        if is_spec:
            eval_groups = eval_groups + [{lang: next(iter(words))} for lang, words in gold.items() if words]
    ms_gold = ms_info = None
    if getattr(args, "morphscore", False):
        ms_gold, ms_info = prepare_morphscore_gold(args, args.checkpoint, canonical=is_spec)
        if is_spec:
            eval_groups = eval_groups + [{lang: next(iter(words))} for lang, words in ms_gold.items() if words]
    sequences_by_lang = stability.sequences_by_lang_from_groups(eval_groups)  # type: ignore[arg-type]
    induce_fn_by_lang = build_induce_fn_by_lang(model, sequences_by_lang, args)
    is_indigenous_panel = args.eval_data_source == "indigenous_panel"
    anchor = args.anchor_lang or "en"
    eval_info: dict[str, Any] = {
        "data_source": args.eval_data_source, "reportable": args.eval_data_source in ("bouquet_test", "spec", "indigenous_panel"),
        "key_space": "canonical" if is_spec else "raw", "anchor_lang": anchor,
    }
    results: dict[str, Any] = {}
    if is_indigenous_panel:
        results = evaluate_on_indigenous_panel(induce_fn_by_lang, eval_groups, vocab_size=args.vocab_size)
        report_indigenous_panel_eval(results, label=system_label)
    elif is_spec:
        results = _evaluate_spec_parts(induce_fn_by_lang, corpora, args, anchor, system_label)
        eval_info.update(parts=corpora.parts, groups_per_part={p: len(g) for p, g in corpora.parallel.items()},
                         docs_per_language={lang: len(d) for lang, d in corpora.docs.items()},
                         unmapped_keys=corpora.unmapped, load_report=corpora.report.to_dict(),
                         **({"data_cache": corpora.data_cache} if corpora.data_cache else {}))
    else:
        results = evaluate_on_groups(induce_fn_by_lang, eval_groups, anchor_lang=anchor, vocab_size=args.vocab_size)
        report_eval(results, label=system_label)

    if gold is not None:
        # Protocol and split identity are recorded next to the numbers, see morph_protocol.
        results["morphology"] = score_morphology(induce_fn_by_lang, gold, morph_info)
        results["morphology_protocol"] = morph_info
        eval_info["morphology_protocol"] = morph_info

    if ms_gold is not None:
        results["morphscore"] = score_morphscore(induce_fn_by_lang, ms_gold, ms_info)
        eval_info["morphscore_protocol"] = ms_info

    if args.output:
        result_key = args.result_key or system_label
        payload = {result_key: strip_token_freq(results, is_indigenous_panel)}
        eval_output.write_results(args.output, payload, run, spec=spec, checkpoint=args.checkpoint, vocab_json=args.vocab_json,
                                  eval_info=eval_info)
        print(f"wrote results under key {result_key!r} to {args.output}")

    if run.enabled:
        run.log(_log_dict(results, is_indigenous_panel))
        if not is_indigenous_panel:
            from common.wandb_utils import run_logging as wandb_logging

            wandb_logging.log_tokenizer_eval(run, results)
        run.finish()
        print(f"logged results to wandb project={run.project!r} run={run.name!r}")

    return results


def _evaluate_spec_parts(induce_fn_by_lang: InduceSpansFnByLang, corpora: Any, args: argparse.Namespace, anchor: str,
                         label: str) -> dict[str, Any]:
    """Return flat results for the first parallel part, with further parts under "eval_parts"."""
    from common.eval import mix_heldout

    results: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for part, groups in corpora.parallel.items():
        res = evaluate_on_groups(induce_fn_by_lang, groups, anchor_lang=anchor, vocab_size=args.vocab_size)
        report_eval(res, label=f"{label}/{part}")
        if not results:
            results = {**res, "primary_part": part}
        else:
            extra[part] = strip_token_freq(res, False)
    if corpora.docs:
        vocab = mix_heldout.load_vocab_bytes(args.vocab_json) if args.vocab_json else None
        mh = mix_heldout.evaluate_mix_heldout(induce_fn_by_lang, corpora.docs, vocab)
        print(f"  mix_heldout [{len(mh['per_language'])} languages]: {mh['macro']}")
        extra[spec_eval.HELDOUT_PART] = mh
    if extra:
        results["eval_parts"] = extra
    return results


def _log_dict(results: dict[str, Any], is_indigenous_panel: bool) -> dict[str, Any]:
    if is_indigenous_panel:
        return indigenous_panel_wandb_log_dict(results, prefix="eval")
    from common.eval import mix_heldout

    out = eval_wandb_log_dict(results, prefix="eval") if "avg_compression" in results else {}
    for part, res in results.get("eval_parts", {}).items():
        out.update(mix_heldout.wandb_log_dict(res, f"eval/{part}") if part == spec_eval.HELDOUT_PART else eval_wandb_log_dict(res, f"eval/{part}"))
    if not out:
        for lang, m in results.get("morphology", {}).items():
            out[f"eval/morphology_med/{lang}"] = m["med"]
    if results.get("morphscore"):
        from common.eval import morphscore

        out.update(morphscore.wandb_log_dict(results["morphscore"], "eval"))
    return out
