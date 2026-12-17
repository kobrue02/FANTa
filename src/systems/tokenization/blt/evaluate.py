"""Held-out evaluation of BLT's entropy-based patch boundaries (facebook/blt-1b)."""

import argparse
from typing import Any

from common.utils import config_file
from common.eval import cross_tokenizer
from common.eval import eval_output
from common.eval import spec_eval
from common.eval.cross_tokenizer import InduceSpansFnByLang
from systems.tokenization.common import eval_groups as eval_groups_lib
from systems.tokenization.bpe import train

from systems.tokenization.blt import model as blt_model
from systems.tokenization.blt import induction


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate BLT's entropy-based patch boundaries on held-out data.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device of the entropy model.")
    parser.add_argument("--eval-data-source", choices=["bouquet", "bouquet_test", "synthetic", "indigenous_panel"], default="bouquet",
                        help="Held-out data; bouquet_test is for final reported numbers only.")
    parser.add_argument("--num-groups", type=int, default=None, help="Cap on the number of held-out groups.")
    parser.add_argument("--output", type=str, default=None, help="Results JSON (default: stdout).")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="blt")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--morphology-gold-dir", type=str, default=None, help="Gold directory for morphology scoring.")
    cross_tokenizer.add_morphology_protocol_args(parser)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    spec_eval.check_reportable_source(args.eval_data_source, reporting=bool(args.output))
    eval_groups = eval_groups_lib.load_eval_groups(args, train._QUICK_TEST_GROUPS)
    is_indigenous_panel = args.eval_data_source == "indigenous_panel"
    print(f"eval_data_source={args.eval_data_source} groups={len(eval_groups)} device={args.device}")

    model = blt_model.load_entropy_model(device=args.device)
    print(f"loaded facebook/blt-1b entropy model: {model.num_parameters():,} parameters")

    induce_fn_by_lang: InduceSpansFnByLang = {
        lang: (lambda raw, m=model, d=args.device: induction.induce_spans(m, raw, device=d))  # type: ignore[misc]
        for group in eval_groups
        for lang in group
    }

    if is_indigenous_panel:
        results = cross_tokenizer.evaluate_on_indigenous_panel(induce_fn_by_lang, eval_groups)
        cross_tokenizer.report_indigenous_panel_eval(results, label="blt")
        clean_results = {
            "combined": {k: v for k, v in results["combined"].items() if k != "token_freq"},
            "token_parity_by_anchor": {
                anchor: {k: v for k, v in anchor_results.items() if k != "token_freq"}
                for anchor, anchor_results in results["token_parity_by_anchor"].items()
            },
            "morphology_spread": results["morphology_spread"],
        }
    else:
        # No vocab_size: BLT has no fixed vocabulary.
        results = cross_tokenizer.evaluate_on_groups(induce_fn_by_lang, eval_groups)
        cross_tokenizer.report_eval(results, label="blt")
        clean_results = {k: v for k, v in results.items() if k != "token_freq"}

    if args.morphology_gold_dir:
        gold, morph_info = cross_tokenizer.prepare_morphology_gold(args, None, canonical=False)
        clean_results["morphology"] = cross_tokenizer.score_morphology(induce_fn_by_lang, gold, morph_info)
        clean_results["morphology_protocol"] = morph_info

    all_results = {"facebook/blt-1b": clean_results}
    run = eval_output.start_run("blt", args, {
        "eval_data_source": args.eval_data_source, "num_groups": args.num_groups, "device": args.device,
        "num_parameters": model.num_parameters(), "morphology_protocol": args.morphology_protocol,
    })
    if args.output:
        info = {"data_source": args.eval_data_source, "reportable": args.eval_data_source in ("bouquet_test", "indigenous_panel"),
                "key_space": "raw", "morphology_protocol": clean_results.get("morphology_protocol")}
        eval_output.write_results(args.output, all_results, run, eval_info=info)
        print(f"\nwrote results to {args.output}")

    if args.use_wandb:
        summary = clean_results["combined"] if is_indigenous_panel else clean_results
        log_dict = {
            "blt/avg_compression": summary["avg_compression"],
            "blt/gini": summary["gini"],
            **{f"blt/renyi/{lang}": v for lang, v in summary["renyi"].items()},
            **{f"blt/compression/{lang}": v for lang, v in summary["per_lang_compression"].items()},
            **{f"blt/fertility/{lang}": v for lang, v in summary["fertility"].items()},
        }
        if is_indigenous_panel:
            log_dict.update(
                {f"blt/morphology_spread/{k}": v for k, v in clean_results["morphology_spread"].items()}
            )
        run.log(log_dict)
        run.finish()
        print(f"logged to wandb project={args.wandb_project!r}")

    return all_results


def run_quick_test() -> dict[str, Any]:
    """Quick test on synthetic data with the real weights (needs HF access)."""
    model = blt_model.load_entropy_model()
    text = "The quick brown fox jumps über den Zaun. 你好世界 🎉"
    spans = induction.induce_spans(model, text)
    assert b"".join(spans) == text.encode("utf-8"), "patch reconstruction did not round-trip"
    assert len(spans) < len(text.encode("utf-8")), "at least some bytes should merge into multi-byte patches"

    all_results = main(["--eval-data-source", "synthetic", "--num-groups", "2"])
    assert set(all_results) == {"facebook/blt-1b"}
    result = all_results["facebook/blt-1b"]
    assert result["avg_compression"] >= 1.0
    assert 0.0 <= result["gini"] <= 1.0

    print("\nblt quick test passed.")
    return all_results


if __name__ == "__main__":
    main()
