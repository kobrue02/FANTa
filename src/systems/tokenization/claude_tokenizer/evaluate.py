"""Held-out token counts of Claude models via Anthropic's count_tokens API."""

import argparse
import json
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable
from typing import Any

import numpy as np

from common.utils import config_file
from common.eval import metrics
from common.eval import parity
from common.eval import reporting
from common.eval import eval_output, spec_eval
from common.eval.cross_tokenizer import EvalGroup

from systems.tokenization.common import eval_groups as eval_groups_lib
from systems.tokenization.bpe import train

from systems.tokenization.claude_tokenizer import helpers as claude_helpers
from systems.tokenization.claude_tokenizer import model as claude_tokenizer_model

CountFn = Callable[[str], int]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Claude models' token counts on held-out data via the count_tokens API.")
    parser.add_argument("--model", type=str, required=True, help="Comma-separated Claude model names.")
    parser.add_argument("--rpm", type=int, default=2000, help="Requests-per-minute cap shared by all models and threads.")
    parser.add_argument("--max-workers", type=int, default=25, help="Concurrent request threads.")
    parser.add_argument("--eval-data-source", choices=["bouquet", "bouquet_test", "synthetic", "indigenous_panel"], default="bouquet",
                        help="Held-out data; bouquet_test is for final reported numbers only.")
    parser.add_argument("--num-groups", type=int, default=None, help="Cap on the number of held-out groups.")
    parser.add_argument("--max-samples-per-pair", type=int, default=None, help="Row cap per language pair (indigenous_panel only).")
    parser.add_argument("--output", type=str, default=None, help="Combined results JSON (default: stdout).")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Per-model count checkpoints for resuming (default: <output>.checkpoint/).")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="claude_tokenizer")
    parser.add_argument("--run-name", type=str, default="")
    return parser


def _load_checkpoint(checkpoint_path: str | None) -> dict[tuple[int, str], int]:
    counts: dict[tuple[int, str], int] = {}
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return counts
    with open(checkpoint_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                counts[(row["group"], row["lang"])] = row["count"]
            except (json.JSONDecodeError, KeyError):
                # A killed job can leave a half-written last line; skip it.
                continue
    return counts


def evaluate_claude_on_groups(
    eval_groups: list[EvalGroup],
    count_fn: CountFn,
    anchor_lang: str = "eng",
    max_workers: int = 25,
    progress_every: int = 1000,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    """Computes compression, fertility and token parity from API token counts, resumable via checkpoint_path.

    Args:
        count_fn: text -> token count, bound to one model and rate limiter.
    """
    tasks_all = [(gi, lang, text) for gi, group in enumerate(eval_groups) for lang, text in group.items()]

    counts = _load_checkpoint(checkpoint_path)
    if counts:
        print(f"  resuming from checkpoint: {len(counts)} (group, lang) calls already done, skipping those")

    tasks = [(gi, lang, text) for gi, lang, text in tasks_all if (gi, lang) not in counts]
    skipped = len(tasks_all) - len(tasks)

    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    checkpoint_file = open(checkpoint_path, "a", encoding="utf-8") if checkpoint_path else None
    checkpoint_lock = threading.Lock()

    errors: list[tuple[int, str, str]] = []
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_to_task = {ex.submit(count_fn, text): (gi, lang) for gi, lang, text in tasks}  # type: ignore[arg-type]
            done = 0
            for fut in as_completed(future_to_task):
                gi, lang = future_to_task[fut]
                try:
                    count = fut.result()
                    counts[(gi, lang)] = count
                    if checkpoint_file is not None:
                        with checkpoint_lock:
                            checkpoint_file.write(json.dumps({"group": gi, "lang": lang, "count": count}) + "\n")
                            checkpoint_file.flush()
                except Exception as e:  # noqa: BLE001
                    cause = e.__cause__
                    detail = f"{type(e).__name__}: {e}"
                    if cause is not None:
                        # Include the cause, since count()'s RuntimeError hides the real reason.
                        detail += f" (caused by {type(cause).__name__}: {cause})"
                    errors.append((gi, lang, detail))
                    print(f"  [FAILED] group={gi} lang={lang}: {detail}", flush=True)
                done += 1
                if progress_every and done % progress_every == 0:
                    print(
                        f"  ...{done}/{len(tasks)} count_tokens calls done this run "
                        f"({len(errors)} failed so far, {skipped} already skipped via checkpoint)"
                    )
    finally:
        if checkpoint_file is not None:
            checkpoint_file.close()

    if errors:
        print(
            f"  {len(errors)} of {len(tasks)} count_tokens calls failed and were dropped from aggregate stats"
        )

    compressions_by_lang: dict[str, list[float]] = defaultdict(list)
    word_counts: dict[str, int] = defaultdict(int)
    token_counts_by_lang: dict[str, int] = defaultdict(int)
    paired_anchor_counts: dict[str, list[int]] = defaultdict(list)
    paired_lang_counts: dict[str, list[int]] = defaultdict(list)
    anchor_found = False

    for gi, group in enumerate(eval_groups):
        num_tokens_this_group: dict[str, int] = {}
        for lang, text in group.items():
            cached_count = counts.get((gi, lang))
            if cached_count is None:
                continue
            raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
            compressions_by_lang[lang].append(metrics.compression_rate(len(raw), cached_count))
            word_counts[lang] += reporting.word_count(text)
            token_counts_by_lang[lang] += cached_count
            num_tokens_this_group[lang] = cached_count

        anchor_key = parity._find_anchor_key(num_tokens_this_group, anchor_lang)
        if anchor_key is not None:
            anchor_found = True
            anchor_count = num_tokens_this_group[anchor_key]
            for lang, lang_count in num_tokens_this_group.items():
                paired_anchor_counts[lang].append(anchor_count)
                paired_lang_counts[lang].append(lang_count)

    per_lang_compression = {lang: float(np.mean(v)) for lang, v in compressions_by_lang.items()}
    avg_compression = float(np.mean(list(per_lang_compression.values()))) if per_lang_compression else 0.0
    fertility_by_lang = {
        lang: metrics.fertility(token_counts_by_lang[lang], word_counts.get(lang, 0)) for lang in token_counts_by_lang
    }
    token_parity_anchor = anchor_lang if anchor_found else next(iter(token_counts_by_lang), anchor_lang)
    token_parity = {}
    for lang in token_counts_by_lang:
        a_counts = paired_anchor_counts.get(lang, [])
        l_counts = paired_lang_counts.get(lang, [])
        if a_counts and sum(a_counts) > 0:
            token_parity[lang] = (sum(l_counts) / len(l_counts)) / (sum(a_counts) / len(a_counts))
        else:
            token_parity[lang] = 1.0
    token_parity_gm, token_parity_spread = parity.anchor_invariant_parity(token_parity)
    gini = metrics.gini_coefficient(list(token_parity.values())) if token_parity else None

    return {
        "per_lang_compression": per_lang_compression,
        "avg_compression": avg_compression,
        "fertility": fertility_by_lang,
        "token_parity": token_parity,
        "token_parity_anchor": token_parity_anchor,
        "token_parity_gm": token_parity_gm,
        "token_parity_spread": token_parity_spread,
        "renyi": {},
        "gini": gini,
        "num_failed_calls": len(errors),
        "num_total_calls": len(tasks_all),
        "num_skipped_via_checkpoint": skipped,
    }


def evaluate_claude_on_indigenous_panel(
    eval_groups: list[EvalGroup],
    count_fn: CountFn,
    max_workers: int = 25,
    progress_every: int = 1000,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    """Claude version of the indigenous panel evaluation, with one run and checkpoint file per anchor."""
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

    token_parity_by_anchor = {}
    per_lang_compression = {}
    fertility_by_lang = {}
    total_calls = total_failed = total_skipped = 0
    for anchor, anchor_groups in groups_by_anchor.items():
        anchor_ckpt = f"{checkpoint_path}.{anchor}.jsonl" if checkpoint_path else None
        anchor_results = evaluate_claude_on_groups(
            anchor_groups, count_fn, anchor_lang=anchor, max_workers=max_workers,
            progress_every=progress_every, checkpoint_path=anchor_ckpt,
        )
        token_parity_by_anchor[anchor] = anchor_results
        per_lang_compression.update(anchor_results["per_lang_compression"])
        fertility_by_lang.update(anchor_results["fertility"])
        total_calls += anchor_results["num_total_calls"]
        total_failed += anchor_results["num_failed_calls"]
        total_skipped += anchor_results["num_skipped_via_checkpoint"]

    avg_compression = float(np.mean(list(per_lang_compression.values()))) if per_lang_compression else 0.0
    fertility_vals = [v for v in fertility_by_lang.values() if v > 0]
    compression_vals = [v for v in per_lang_compression.values() if v > 0]
    morphology_spread = {
        "fertility_spread": (max(fertility_vals) / min(fertility_vals)) if fertility_vals else 1.0,
        "compression_spread": (max(compression_vals) / min(compression_vals)) if compression_vals else 1.0,
    }

    return {
        "combined": {
            "avg_compression": avg_compression,
            "per_lang_compression": per_lang_compression,
            "fertility": fertility_by_lang,
            "renyi": {},
            "gini": None,
        },
        "token_parity_by_anchor": token_parity_by_anchor,
        "morphology_spread": morphology_spread,
        "num_total_calls": total_calls,
        "num_failed_calls": total_failed,
        "num_skipped_via_checkpoint": total_skipped,
    }


def report_claude_indigenous_panel_eval(results: dict[str, Any], label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}indigenous_panel evaluation (mixed-anchor, compression/fertility only; "
          f"see evaluate_claude_on_indigenous_panel's own docstring):")
    skipped = results.get("num_skipped_via_checkpoint", 0)
    skipped_note = f", {skipped} resumed from checkpoint" if skipped else ""
    print(f"  count_tokens calls: {results['num_total_calls']} total, {results['num_failed_calls']} failed{skipped_note}")
    print(
        f"  panel-wide fertility_spread={results['morphology_spread']['fertility_spread']:.3f}  "
        f"compression_spread={results['morphology_spread']['compression_spread']:.3f}"
    )
    combined = results["combined"]
    print(f"  avg_compression={combined['avg_compression']:.2f}")
    print("  per-language compression / fertility (anchor-free, comparable across the whole panel):")
    for lang in sorted(combined["per_lang_compression"]):
        print(
            f"    {lang}: compression={combined['per_lang_compression'][lang]:.2f}  "
            f"fertility={combined['fertility'].get(lang, 0.0):.2f}"
        )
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


def report_claude_eval(results: dict[str, Any], label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}held-out evaluation (compression / fertility / token parity / gini; "
          f"no renyi, since the API never exposes per-token frequencies):")
    print(f"  avg_compression={results['avg_compression']:.2f}  gini={results['gini']:.4f}")
    if results.get("num_total_calls"):
        skipped = results.get("num_skipped_via_checkpoint", 0)
        skipped_note = f", {skipped} resumed from checkpoint" if skipped else ""
        print(f"  count_tokens calls: {results['num_total_calls']} total, {results['num_failed_calls']} failed{skipped_note}")
    if "token_parity_spread" in results:
        print(f"  token_parity_spread (anchor-invariant, max/min across languages)={results['token_parity_spread']:.3f}")
    anchor = results.get("token_parity_anchor", "eng")
    print(
        f"  per-language compression / fertility / token parity vs {anchor}=1.0 / "
        f"anchor-invariant token parity vs the geometric mean=1.0:"
    )
    token_parity_gm = results.get("token_parity_gm", {})
    for lang in sorted(results["per_lang_compression"]):
        print(
            f"    {lang}: compression={results['per_lang_compression'][lang]:.2f}  "
            f"fertility={results['fertility'].get(lang, 0.0):.2f}  "
            f"token_parity={results['token_parity'].get(lang, 1.0):.3f}  "
            f"token_parity_gm={token_parity_gm.get(lang, 1.0):.3f}"
        )


def claude_wandb_log_dict(results: dict[str, Any], prefix: str = "eval") -> dict[str, Any]:
    log_dict: dict[str, Any] = {f"{prefix}/avg_compression": results["avg_compression"]}
    if "token_parity_spread" in results:
        log_dict[f"{prefix}/token_parity_spread"] = results["token_parity_spread"]
    log_dict.update({f"{prefix}/compression/{lang}": v for lang, v in results["per_lang_compression"].items()})
    log_dict.update({f"{prefix}/fertility/{lang}": v for lang, v in results["fertility"].items()})
    log_dict.update({f"{prefix}/token_parity/{lang}": v for lang, v in results["token_parity"].items()})
    log_dict.update({f"{prefix}/token_parity_gm/{lang}": v for lang, v in results.get("token_parity_gm", {}).items()})
    return log_dict


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    spec_eval.check_reportable_source(args.eval_data_source, reporting=bool(args.output))
    models = [m.strip() for m in args.model.split(",")]

    eval_groups = eval_groups_lib.load_eval_groups(args, train._QUICK_TEST_GROUPS)
    print(
        f"eval_data_source={args.eval_data_source} groups={len(eval_groups)} models={models} "
        f"rpm={args.rpm} max_workers={args.max_workers}"
    )

    # One rate limiter shared by all models in this run.
    rate_limiter = claude_helpers.RateLimiter(max_calls=args.rpm, period=60.0)

    checkpoint_dir = args.checkpoint_dir or (f"{args.output}.checkpoint" if args.output else None)
    if checkpoint_dir:
        print(f"checkpointing enabled: {checkpoint_dir}/<model>.jsonl (resumes automatically if this run is interrupted)")
    else:
        print("no --output/--checkpoint-dir given; checkpointing disabled, an interrupted run can't resume")

    is_indigenous_panel = args.eval_data_source == "indigenous_panel"
    all_results: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for model in models:
        checkpoint_path = os.path.join(checkpoint_dir, f"{model}.jsonl") if checkpoint_dir else None
        try:
            counter = claude_tokenizer_model.ClaudeTokenCounter(model, rate_limiter)
            if is_indigenous_panel:
                results = evaluate_claude_on_indigenous_panel(
                    eval_groups, counter.count, max_workers=args.max_workers, checkpoint_path=checkpoint_path
                )
            else:
                results = evaluate_claude_on_groups(
                    eval_groups, counter.count, max_workers=args.max_workers, checkpoint_path=checkpoint_path
                )
        except Exception as e:  # noqa: BLE001
            print(f"\n[{model}] FAILED: {type(e).__name__}: {e}")
            failed[model] = f"{type(e).__name__}: {e}"
            continue
        if is_indigenous_panel:
            report_claude_indigenous_panel_eval(results, label=model)
        else:
            report_claude_eval(results, label=model)
        all_results[model] = results

    if failed:
        print(f"\n{len(failed)}/{len(models)} model(s) failed: {list(failed)}; see FAILED lines above for why")
        all_results["_failed"] = failed

    run = eval_output.start_run("claude_tokenizer", args, {
        "models": models, "eval_data_source": args.eval_data_source, "num_groups": args.num_groups, "rpm": args.rpm,
        "max_workers": args.max_workers, "checkpoint_dir": checkpoint_dir, "failed_models": list(failed),
    })
    if args.output:
        info = {"data_source": args.eval_data_source, "reportable": args.eval_data_source in ("bouquet_test", "indigenous_panel"),
                "key_space": "raw"}
        eval_output.write_results(args.output, all_results, run, eval_info=info)
        print(f"\nwrote combined results to {args.output}")

    if args.use_wandb:
        import wandb

        successful = {m: r for m, r in all_results.items() if m != "_failed"}
        # indigenous_panel nests avg_compression under "combined".
        avg_compression_of = (lambda r: r["combined"]["avg_compression"]) if is_indigenous_panel else (lambda r: r["avg_compression"])
        summary_rows = [
            [m, avg_compression_of(r), r["num_total_calls"], r["num_failed_calls"]] for m, r in successful.items()
        ]
        run.log(
            {
                "comparison": wandb.Table(  # type: ignore[attr-defined]
                    columns=["model", "avg_compression", "num_total_calls", "num_failed_calls"],
                    data=summary_rows,
                ),
            }
        )
        for model, r in successful.items():
            if is_indigenous_panel:
                log_dict = {
                    f"{model}/avg_compression": r["combined"]["avg_compression"],
                    **{f"{model}/compression/{lang}": v for lang, v in r["combined"]["per_lang_compression"].items()},
                    **{f"{model}/fertility/{lang}": v for lang, v in r["combined"]["fertility"].items()},
                    **{f"{model}/morphology_spread/{k}": v for k, v in r["morphology_spread"].items()},
                }
                for anchor, anchor_results in r["token_parity_by_anchor"].items():
                    log_dict.update(
                        {
                            f"{model}/token_parity_vs_{anchor}/{lang}": v
                            for lang, v in anchor_results["token_parity"].items()
                            if lang != anchor
                        }
                    )
                run.log(log_dict)
            else:
                run.log(claude_wandb_log_dict(r, prefix=model))
        run.finish()
        print(f"logged comparison to wandb project={args.wandb_project!r}")

    return all_results


def run_quick_test() -> dict[str, Any]:
    """Quick test of rate limiter, aggregation and resume; calls the API only if a key is set."""
    import tempfile
    import time

    from systems.tokenization.claude_tokenizer import helpers as claude_helpers
    from systems.tokenization.claude_tokenizer import model as claude_tokenizer_model

    limiter = claude_helpers.RateLimiter(max_calls=3, period=0.5)
    t0 = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - t0 < 0.3, "first 3 acquires should not have blocked"
    t1 = time.monotonic()
    limiter.acquire()
    waited = time.monotonic() - t1
    assert waited > 0.2, f"4th acquire should have blocked for the window to roll over, only waited {waited:.3f}s"

    fake_groups: list[EvalGroup] = [
        {"eng": "the quick brown fox", "deu": "der schnelle braune fuchs springt"},
        {"eng": "hello world", "deu": "hallo welt"},
    ]

    def fake_count(text: str) -> int:
        return len(text.split())

    results = evaluate_claude_on_groups(fake_groups, fake_count, max_workers=4, progress_every=0)
    assert results["renyi"] == {}, "renyi must always be empty; not available from a plain count"
    assert isinstance(results["gini"], float), "gini IS computable from token_parity, unlike renyi"
    assert set(results["per_lang_compression"]) == {"eng", "deu"}
    assert results["token_parity"]["eng"] == 1.0, "anchor's own parity must always be exactly 1.0"
    assert results["num_total_calls"] == 4 and results["num_failed_calls"] == 0
    assert results["num_skipped_via_checkpoint"] == 0, "no checkpoint given; nothing should be skipped"
    assert set(results["token_parity_gm"]) == {"eng", "deu"}
    assert results["token_parity_spread"] >= 1.0
    json.dumps(results, default=str)

    deu_anchored = evaluate_claude_on_groups(fake_groups, fake_count, anchor_lang="deu", max_workers=4, progress_every=0)
    for lang in results["token_parity_gm"]:
        assert abs(results["token_parity_gm"][lang] - deu_anchored["token_parity_gm"][lang]) < 1e-9, (
            f"token_parity_gm[{lang!r}] must be anchor-invariant"
        )
    assert abs(results["token_parity_spread"] - deu_anchored["token_parity_spread"]) < 1e-9

    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "ckpt.jsonl")
        # Pretend (group 0, eng) was completed by an earlier, killed run.
        with open(ckpt, "w", encoding="utf-8") as f:
            f.write(json.dumps({"group": 0, "lang": "eng", "count": fake_count(fake_groups[0]["eng"])}) + "\n")  # type: ignore[arg-type]

        queried: list[str] = []

        def spy_count(text: str) -> int:
            queried.append(text)
            return fake_count(text)

        resumed = evaluate_claude_on_groups(fake_groups, spy_count, max_workers=4, progress_every=0, checkpoint_path=ckpt)
        assert fake_groups[0]["eng"] not in queried, "a checkpoint-resumed (group, lang) must not be re-queried"
        assert resumed["num_skipped_via_checkpoint"] == 1
        assert resumed["num_total_calls"] == 4, "total is the full dataset size, not just this run's remaining tasks"
        for key in ("avg_compression", "per_lang_compression", "fertility", "token_parity"):
            assert resumed[key] == results[key], f"resumed[{key!r}] must exactly match an uninterrupted full run"

        with open(ckpt, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        assert len(lines) == 4, "checkpoint file should end up recording all 4 (group, lang) pairs"

    print("\nclaude_tokenizer quick test passed (RateLimiter pacing + aggregation math + checkpoint resume, no real API call).")

    if os.environ.get("ANTHROPIC_API_KEY"):
        from systems.tokenization.claude_tokenizer import helpers as claude_helpers
        from systems.tokenization.claude_tokenizer import model as claude_tokenizer_model

        counter = claude_tokenizer_model.ClaudeTokenCounter(
            "claude-haiku-4-5-20251001", claude_helpers.RateLimiter(max_calls=10, period=60.0)
        )
        n = counter.count("Hello, Claude")
        assert isinstance(n, int) and n > 0
        print(f"  bonus: a real count_tokens call succeeded (input_tokens={n}).")
    else:
        print("  ANTHROPIC_API_KEY not set; skipping the real-API bonus check (expected in most dev environments).")

    return results


if __name__ == "__main__":
    main()
