"""CLI for running lm-evaluation-harness tasks against a train checkpoint via lm_eval_adapter.ThesisLM."""

import argparse
import json
from typing import Any

from common.utils import config_file

from systems.pretraining import eval_origin
from systems.pretraining import lm_eval_adapter
from systems.pretraining import tokenizer_adapter


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a systems.pretraining.train checkpoint on lm-evaluation-harness's own registered tasks."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="systems.pretraining.train checkpoint (.pt)")
    parser.add_argument("--system", choices=tokenizer_adapter.ALL_SYSTEMS, required=True)
    parser.add_argument("--tokenizer-checkpoint", type=str, required=True)
    parser.add_argument("--vocab-json", type=str, default=None, help="required for the span-family systems (manta/fanta)")
    parser.add_argument("--hash-buckets", type=int, default=0, help="must match the data_prep.py run of the training shards")
    parser.add_argument("--tasks", type=str, required=True, help="comma-separated lm-evaluation-harness task or group names")
    parser.add_argument("--num-fewshot", type=int, default=0, help="in-context demonstrations for every task")
    parser.add_argument("--limit", type=int, default=None, help="cap on scored examples per task")
    parser.add_argument("--include-path", type=str, default=None, help="directory of extra lm-evaluation-harness task YAMLs")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--label", type=str, default="", help="name that groups this run in comparisons (default: --system)")
    parser.add_argument("--output", type=str, default=None, help="write JSON results here (default: print to stdout)")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="pretraining")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--strict-lineage", default="auto", choices=["auto", "true", "false"],
                        help="whether a tokenizer/vocab mismatch with the training shards is an error")
    parser.set_defaults(bootstrap_iters=1000)  # stderr resamples per task (lm_eval's default is 100000)
    return parser


def begin_lm_eval(args: Any, task_names: list[str], train_dir: str | None = None, key: str = "") -> eval_origin.EvalRun:
    """Verify tokenizer and vocab against the training shards, and start the W&B run if requested."""
    return eval_origin.begin_eval(
        "lm_eval", key or args.label or args.system, checkpoint=args.checkpoint, vocab_json=args.vocab_json,
        tokenizer_checkpoint=args.tokenizer_checkpoint, strict=args.strict_lineage, train_dir=train_dir,
        use_wandb=args.use_wandb, project=args.wandb_project, run_name=args.run_name,
        eval_data={"benchmarks": task_names, "num_fewshot": args.num_fewshot, "limit": args.limit},
        config={"system": args.system, "tasks": task_names, "num_fewshot": args.num_fewshot, "limit": args.limit,
                "bootstrap_iters": args.bootstrap_iters, "tokenizer_checkpoint": args.tokenizer_checkpoint},
    )


def emit_record(args: Any, record: dict[str, Any], ev: eval_origin.EvalRun) -> None:
    """Write the record with its provenance, print it, log the task metrics and close the W&B run."""
    ev.finish(record, args.output, metrics=_wandb_log_dict(record["results"]))
    if args.output:
        print(f"wrote results to {args.output}")
    print(json.dumps(record, indent=2, default=str))


def task_manager(include_path: str | None) -> Any:
    """Return a task manager for extra task YAMLs, or None for the harness default."""
    if not include_path:
        return None
    from lm_eval.tasks import TaskManager

    return TaskManager(include_path=include_path)


def _wandb_log_dict(harness_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Flatten lm_eval's per-task results into {"task/metric": value}."""
    log_dict: dict[str, Any] = {}
    for task_name, metrics in harness_results.items():
        if str(task_name).startswith("_"):
            continue
        for key, value in metrics.items():
            if key in ("alias", "samples"):
                continue
            clean_key = key.split(",")[0]
            if isinstance(value, (int, float)):
                log_dict[f"{task_name}/{clean_key}"] = value
    return log_dict


def main(argv: list[str] | None = None) -> None:
    import lm_eval

    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    task_names = [t.strip() for t in args.tasks.split(",")]
    ev = begin_lm_eval(args, task_names)

    lm = lm_eval_adapter.ThesisLM.from_pretrained(
        args.checkpoint, args.system, args.tokenizer_checkpoint,
        vocab_json=args.vocab_json, device=args.device, hash_buckets=args.hash_buckets,
    )

    eval_results = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_names,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        verbosity="ERROR",
        task_manager=task_manager(args.include_path),
    )
    harness_results = eval_results["results"]

    record = {
        "label": args.label or args.system,
        "tasks": task_names,
        "checkpoint": args.checkpoint,
        "system": args.system,
        "tokenizer_checkpoint": args.tokenizer_checkpoint,
        "num_fewshot": args.num_fewshot,
        "results": harness_results,
    }
    emit_record(args, record, ev)


def run_quick_test() -> None:
    """Check that a real blimp task runs through ThesisLM (needs network access)."""
    from systems.tokenization.bpe import model as bpe_model_module
    from systems.tokenization.bpe import train as bpe_train

    import lm_eval

    from systems.pretraining import model as lm_model
    from systems.pretraining import model_configs

    sentences = [text for group in bpe_train._QUICK_TEST_GROUPS for text in group.values()]
    bpe_model = bpe_model_module.fit_bpe(sentences, vocab_size=384)
    id_to_bytes = tokenizer_adapter.TokenizerAdapter._native_id_to_bytes("bpe", bpe_model)
    adapter = tokenizer_adapter.TokenizerAdapter("bpe", bpe_model, id_to_bytes, span_to_id=None, device="cpu")

    model_cfg = model_configs.get_preset("tiny")
    model_cfg.max_seq_len = 64
    model = lm_model.TransformerLM(model_cfg, adapter.vocab_size)
    model.eval()

    lm = lm_eval_adapter.ThesisLM(model=model, adapter=adapter, device="cpu")
    results = lm_eval.simple_evaluate(
        model=lm, tasks=["blimp_adjunct_island"], limit=5, bootstrap_iters=10, verbosity="ERROR",
    )
    task_result = results["results"]["blimp_adjunct_island"]
    assert 0.0 <= task_result["acc,none"] <= 1.0
    assert task_result["sample_len"] == 5

    log_dict = _wandb_log_dict(results["results"])
    assert log_dict["blimp_adjunct_island/acc"] == task_result["acc,none"]

    print("systems.pretraining.cli_lm_eval quick test passed:")
    print(f"  blimp_adjunct_island: acc={task_result['acc,none']:.3f} n={task_result['sample_len']}")


if __name__ == "__main__":
    main()
