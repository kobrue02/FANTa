"""Command-line entry point for ParityBPETrainer."""

import argparse

from common.utils import config_file
from common.utils.vocab import TokenFreqByLang
from systems.tokenization.common import cli_args
from systems.tokenization import spec_cli
from systems.tokenization.common import bpe_family

from systems.tokenization.parity_bpe import model as parity_bpe_model
from systems.tokenization.parity_bpe import induction
from systems.tokenization.parity_bpe import train


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit a Parity-aware BPE tokenizer.")
    config_file.add_dataclass_fields(parser, train.ParityBPEConfig)
    spec_cli.add_spec_args(parser, dev_role=spec_cli.ANCHOR_ROLE)
    cli_args.add_vocab_output_args(parser, "parity_bpe_")
    return parser


def main(argv: list[str] | None = None) -> tuple[parity_bpe_model.ParityBPEModel, TokenFreqByLang, set[bytes]]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    cfg = config_file.config_from_args(args, train.ParityBPEConfig)
    train_groups, eval_groups, data = spec_cli.load_data(args, "parity_bpe")

    print(f"data_spec={args.data_spec} groups={len(train_groups)}\n{cfg}\n")
    run = spec_cli.start_run("parity_bpe", cfg, args, data)
    trainer = train.ParityBPETrainer(cfg, train_groups, eval_groups=eval_groups)  # type: ignore[arg-type]
    trainer.tracking_run = run
    model, token_freq, final_vocab = trainer.train()
    bpe_family.report_and_finish("parity_bpe", cfg, args, data, run, induction.induce_spans, model, train_groups, token_freq, final_vocab)
    return model, token_freq, final_vocab


if __name__ == "__main__":
    main()
