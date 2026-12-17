"""Command-line entry point for BPETrainer."""

import argparse

from common.utils import config_file
from common.utils.vocab import TokenFreqByLang
from systems.tokenization.common import cli_args
from systems.tokenization import spec_cli
from systems.tokenization.common import bpe_family

from systems.tokenization.bpe import model as bpe_model
from systems.tokenization.bpe import induction
from systems.tokenization.bpe import train


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit a byte-level BPE tokenizer.")
    config_file.add_dataclass_fields(parser, train.BPEConfig)
    spec_cli.add_spec_args(parser)
    cli_args.add_vocab_output_args(parser, "bpe_")
    return parser


def main(argv: list[str] | None = None) -> tuple[bpe_model.BPEModel, TokenFreqByLang, set[bytes]]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    cfg = config_file.config_from_args(args, train.BPEConfig)
    train_groups, eval_groups, data = spec_cli.load_data(args, "bpe")

    print(f"data_spec={args.data_spec} groups={len(train_groups)}\n{cfg}\n")
    run = spec_cli.start_run("bpe", cfg, args, data)
    trainer = train.BPETrainer(cfg, train_groups, eval_groups=eval_groups)  # type: ignore[arg-type]
    trainer.tracking_run = run
    model, token_freq, final_vocab = trainer.train()
    bpe_family.report_and_finish("bpe", cfg, args, data, run, induction.induce_spans, model, train_groups, token_freq, final_vocab)
    return model, token_freq, final_vocab


if __name__ == "__main__":
    main()
