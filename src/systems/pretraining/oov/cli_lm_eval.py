"""Run lm-evaluation-harness tasks against a byte-decoder (--oov-bytes-cap) checkpoint."""

from common.utils import config_file

from systems.pretraining import cli_lm_eval as plain
from systems.pretraining.oov import lm_eval_adapter


def build_arg_parser():  # type: ignore[no-untyped-def]
    parser = plain.build_arg_parser()
    for action in parser._actions:
        if action.dest == "system":
            action.required, action.default = False, "fanta"
    parser.add_argument("--shard-dir", type=str, required=True, help="the --oov-bytes-cap prep the checkpoint trained on")
    return parser


def main(argv: list[str] | None = None) -> None:
    import lm_eval

    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    task_names = [t.strip() for t in args.tasks.split(",")]
    ev = plain.begin_lm_eval(args, task_names, train_dir=args.shard_dir, key=args.label or f"{args.system}_oov")
    lm = lm_eval_adapter.OovThesisLM.from_pretrained(
        args.checkpoint, args.shard_dir, args.tokenizer_checkpoint, args.vocab_json, system=args.system, device=args.device
    )
    eval_results = lm_eval.simple_evaluate(
        model=lm, tasks=task_names, num_fewshot=args.num_fewshot, limit=args.limit,
        bootstrap_iters=args.bootstrap_iters, verbosity="ERROR", task_manager=plain.task_manager(args.include_path),
    )
    harness_results = eval_results["results"]
    record = {
        "label": args.label or f"{args.system}_oov", "tasks": task_names, "checkpoint": args.checkpoint,
        "system": args.system, "tokenizer_checkpoint": args.tokenizer_checkpoint, "shard_dir": args.shard_dir,
        "num_fewshot": args.num_fewshot, "results": harness_results,
    }
    plain.emit_record(args, record, ev)


if __name__ == "__main__":
    main()
