"""Held-out evaluation of HuggingFace tokenizers given by --hf-repo-id."""

import argparse
import json
from typing import Any

from common.utils import config_file
from common.eval import cross_tokenizer
from common.eval import eval_output
from common.eval import spec_eval
from common.eval.cross_tokenizer import EvalGroup, InduceSpansFnByLang
from systems.tokenization.common import eval_groups as eval_groups_lib
from systems.tokenization.bpe import train

from systems.tokenization.hf_frontier import helpers
from systems.tokenization.hf_frontier import model
from systems.tokenization.hf_frontier import induction


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the tokenizers of HuggingFace repos on held-out data (no model weights).")
    parser.add_argument("--hf-repo-id", type=str, required=True, help="Comma-separated HuggingFace model repos.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Execute the repos' own tokenizer code.")
    parser.add_argument("--eval-data-source", choices=["bouquet", "bouquet_test", "synthetic", "indigenous_panel"], default="bouquet",
                        help="Held-out data; bouquet_test is for final reported numbers only.")
    parser.add_argument("--languages-file", type=str, default=None, help="Keep only the BOUQuET language codes listed in this file.")
    parser.add_argument("--num-groups", type=int, default=None, help="Cap on the number of held-out groups.")
    parser.add_argument("--output", type=str, default=None, help="Combined results JSON (default: stdout).")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="hf_frontier")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--morphology-gold-dir", type=str, default=None, help="Gold directory for morphology scoring.")
    cross_tokenizer.add_morphology_protocol_args(parser)
    return parser


def _evaluate_one(
    repo_id: str,
    eval_groups: list[EvalGroup],
    trust_remote_code: bool,
    indigenous_panel: bool = False,
    morphology_gold: tuple[dict, dict[str, Any]] | None = None,
) -> tuple[model.HFFrontierTokenizer, dict[str, Any]]:
    wrapped = model.HFFrontierTokenizer.load(repo_id, trust_remote_code=trust_remote_code)
    print(f"\nhf_repo_id={repo_id} span_method={wrapped.span_method} native_vocab_size={wrapped.vocab_size}")

    induce_fn_by_lang: InduceSpansFnByLang = {
        lang: (lambda raw, w=wrapped: induction.induce_spans(w, raw))  # type: ignore[misc]
        for group in eval_groups
        for lang in group
    }
    if indigenous_panel:
        results = cross_tokenizer.evaluate_on_indigenous_panel(induce_fn_by_lang, eval_groups, vocab_size=wrapped.vocab_size)
        cross_tokenizer.report_indigenous_panel_eval(results, label=repo_id)
    else:
        results = cross_tokenizer.evaluate_on_groups(induce_fn_by_lang, eval_groups, vocab_size=wrapped.vocab_size)
        cross_tokenizer.report_eval(results, label=repo_id)

    if morphology_gold:
        gold, info = morphology_gold
        info = dict(info)
        results["morphology"] = cross_tokenizer.score_morphology(induce_fn_by_lang, gold, info)
        results["morphology_protocol"] = info

    return wrapped, results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    spec_eval.check_reportable_source(args.eval_data_source, reporting=bool(args.output))
    repo_ids = [r.strip() for r in args.hf_repo_id.split(",")]
    morphology_gold = cross_tokenizer.prepare_morphology_gold(args, None, canonical=False) if args.morphology_gold_dir else None

    eval_groups = eval_groups_lib.load_eval_groups(args, train._QUICK_TEST_GROUPS)
    print(f"eval_data_source={args.eval_data_source} groups={len(eval_groups)} repos={repo_ids}")

    is_indigenous_panel = args.eval_data_source == "indigenous_panel"
    all_results: dict[str, Any] = {}
    all_wrapped: dict[str, model.HFFrontierTokenizer] = {}
    failed: dict[str, str] = {}
    for repo_id in repo_ids:
        try:
            wrapped, results = _evaluate_one(
                repo_id, eval_groups, args.trust_remote_code,
                indigenous_panel=is_indigenous_panel, morphology_gold=morphology_gold,
            )
        except Exception as e:  # noqa: BLE001
            print(f"\n[{repo_id}] FAILED: {type(e).__name__}: {e}")
            failed[repo_id] = f"{type(e).__name__}: {e}"
            continue
        all_wrapped[repo_id] = wrapped
        # token_freq has bytes keys, which are not valid JSON.
        all_results[repo_id] = cross_tokenizer.strip_token_freq(results, is_indigenous_panel)

    if failed:
        print(f"\n{len(failed)}/{len(repo_ids)} repo(s) failed: {list(failed)}; see FAILED lines above for why")
        all_results["_failed"] = failed  # only added when non-empty

    run = eval_output.start_run("hf_frontier", args, {
        "hf_repo_ids": repo_ids, "eval_data_source": args.eval_data_source, "num_groups": args.num_groups,
        "morphology_protocol": args.morphology_protocol,
    })
    if args.output:
        info = {"data_source": args.eval_data_source, "reportable": args.eval_data_source in ("bouquet_test", "indigenous_panel"),
                "key_space": "raw", "morphology_protocol": morphology_gold[1] if morphology_gold else None}
        eval_output.write_results(args.output, all_results, run, eval_info=info)
        print(f"\nwrote combined results to {args.output}")

    if args.use_wandb:
        import wandb

        run.update_config({
                "hf_repo_ids": repo_ids,
                "trust_remote_code": args.trust_remote_code,
                "unk_policy": helpers.DEFAULT_UNK_POLICY,
                "eval_data_source": args.eval_data_source,
                "num_groups": args.num_groups,
                "failed_repos": list(failed),
            },
        )
        successful = {r: res for r, res in all_results.items() if r != "_failed"}
        # indigenous_panel nests the summary metrics under "combined".
        summary = (lambda r: r["combined"]) if is_indigenous_panel else (lambda r: r)
        summary_rows = [
            [repo_id, all_wrapped[repo_id].span_method, all_wrapped[repo_id].vocab_size,
             summary(r)["avg_compression"], summary(r)["gini"]]
            for repo_id, r in successful.items()
        ]
        run.log(
            {
                "comparison": wandb.Table(  # type: ignore[attr-defined]
                    columns=["hf_repo_id", "span_method", "native_vocab_size", "avg_compression", "gini"],
                    data=summary_rows,
                ),
            }
        )
        for repo_id, r in successful.items():
            c = summary(r)
            log_dict = {
                f"{repo_id}/avg_compression": c["avg_compression"],
                f"{repo_id}/gini": c["gini"],
                **{f"{repo_id}/renyi/{lang}": v for lang, v in c["renyi"].items()},
                **{f"{repo_id}/compression/{lang}": v for lang, v in c["per_lang_compression"].items()},
                **{f"{repo_id}/fertility/{lang}": v for lang, v in c["fertility"].items()},
            }
            if is_indigenous_panel:
                log_dict.update(
                    {f"{repo_id}/morphology_spread/{k}": v for k, v in r["morphology_spread"].items()}
                )
                for anchor, anchor_results in r["token_parity_by_anchor"].items():
                    log_dict.update(
                        {
                            f"{repo_id}/token_parity_vs_{anchor}/{lang}": v
                            for lang, v in anchor_results["token_parity"].items()
                            if lang != anchor
                        }
                    )
            run.log(log_dict)
        run.finish()
        print(f"logged comparison to wandb project={args.wandb_project!r}")

    return all_results


def run_quick_test() -> dict[str, Any]:
    """Quick test with gpt2 (needs network): round-trip, multi-repo output, anchor invariance and error isolation."""
    import tempfile
    import os

    wrapped = model.HFFrontierTokenizer.load("gpt2")
    assert wrapped.span_method == "byte_level"
    spans = wrapped.induce_spans(model._CANARY_TEXT)
    assert b"".join(spans) == model._CANARY_TEXT.encode("utf-8"), "span reconstruction did not round-trip"

    with tempfile.TemporaryDirectory() as d:
        out_path = os.path.join(d, "results.json")
        all_results = main(["--hf-repo-id", "gpt2,gpt2", "--eval-data-source", "synthetic", "--output", out_path])
        assert set(all_results) == {"gpt2"}, "comma-separated dupes should collapse to one dict key, as expected"
        gpt2_result = all_results["gpt2"]
        assert set(gpt2_result["token_parity_gm"]) == set(gpt2_result["token_parity"])
        assert gpt2_result["token_parity_spread"] >= 1.0

        # Anchor-invariance check.
        induce_fn = {"eng": wrapped.induce_spans, "deu": wrapped.induce_spans}
        eng_anchored = cross_tokenizer.evaluate_on_groups(induce_fn, train._QUICK_TEST_GROUPS, anchor_lang="eng")  # type: ignore[arg-type]
        deu_anchored = cross_tokenizer.evaluate_on_groups(induce_fn, train._QUICK_TEST_GROUPS, anchor_lang="deu")  # type: ignore[arg-type]
        for lang in eng_anchored["token_parity_gm"]:
            assert abs(eng_anchored["token_parity_gm"][lang] - deu_anchored["token_parity_gm"][lang]) < 1e-9, (
                f"token_parity_gm[{lang!r}] must be anchor-invariant, "
                f"got {eng_anchored['token_parity_gm'][lang]} (eng-anchored) vs "
                f"{deu_anchored['token_parity_gm'][lang]} (deu-anchored)"
            )
        assert abs(eng_anchored["token_parity_spread"] - deu_anchored["token_parity_spread"]) < 1e-9
        with open(out_path) as f:
            reloaded = json.load(f)
        assert reloaded.pop("_provenance")["result_provenance_version"] >= 1
        assert reloaded == all_results, "the JSON file written to --output must match what main() returned"

        mixed_results = main([
            "--hf-repo-id", "gpt2,this-repo-genuinely-does-not-exist/nope",
            "--eval-data-source", "synthetic",
        ])
        assert set(mixed_results) == {"gpt2", "_failed"}, "a bad repo must not take gpt2's real result down with it"
        assert "this-repo-genuinely-does-not-exist/nope" in mixed_results["_failed"]
        assert mixed_results["gpt2"] == all_results["gpt2"], "the good repo's result must be unaffected by the bad one"

    print("\nhf_frontier quick test passed.")
    return all_results


if __name__ == "__main__":
    main()
