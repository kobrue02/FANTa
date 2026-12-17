"""Command-line entry point for MantaTrainer."""

import argparse

from common.utils import config_file
from common.eval import reporting
from common.eval import stability
from common.utils import vocab
from common.utils.vocab import TokenFreqByLang
from systems.tokenization.common import cli_args
from systems.tokenization.common import induce
from systems.tokenization import spec_cli

from systems.tokenization.manta import model as manta_model
from systems.tokenization.manta import train


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the MANTa baseline tokenizer.")
    config_file.add_dataclass_fields(parser, train.MantaConfig)
    spec_cli.add_spec_args(parser)
    cli_args.add_vocab_output_args(parser, "manta_")
    return parser


def main(argv: list[str] | None = None) -> tuple[manta_model.MantaModel, TokenFreqByLang, set[bytes]]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    cfg = config_file.config_from_args(args, train.MantaConfig)
    train_groups, eval_groups, data = spec_cli.load_data(args, "manta")

    print(f"data_spec={args.data_spec} groups={len(train_groups)}\n{cfg}\n")
    run = spec_cli.start_run("manta", cfg, args, data)
    trainer = train.MantaTrainer(cfg, train_groups, eval_groups=eval_groups)  # type: ignore[arg-type]
    trainer.tracking_run = run
    model, token_freq, final_vocab = trainer.train()
    reporting.report_collapse(token_freq, final_vocab)
    reporting.report_fertility(reporting.fertility_by_lang(token_freq, train_groups))  # type: ignore[arg-type]

    device = next(model.parameters()).device
    sequences_by_lang = stability.sequences_by_lang_from_groups(train_groups)  # type: ignore[arg-type]

    induce_fn_by_lang = induce.induce_fn_by_lang(model, device, sequences_by_lang)
    reporting.report_stability(
        stability.stability_by_lang(induce_fn_by_lang, sequences_by_lang, seed=cfg.seed)  # type: ignore[arg-type]
    )

    vocab.report_and_save_vocab(token_freq, cfg.vocab_size, args.vocab_out, args.vocab_stats_out, args.vocab_preview)
    spec_cli.finish("manta", cfg, args, data, run, token_freq, args.vocab_out)
    run.finish()
    return model, token_freq, final_vocab


if __name__ == "__main__":
    main()
