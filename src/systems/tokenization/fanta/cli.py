"""Command-line entry point for FantaTrainer."""

import argparse

from common.utils import config_file
from common.eval import reporting
from common.eval import stability
from common.utils import vocab
from common.utils.vocab import TokenFreqByLang
from systems.tokenization.common import cli_args
from systems.tokenization.common import induce

from systems.tokenization.fanta import model as fanta_model
from systems.tokenization.fanta import spec_data as fanta_spec
from systems.tokenization.fanta import train


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train FANTA (MANTa + a differentiable Gini fairness penalty).")
    config_file.add_dataclass_fields(parser, train.FantaConfig)
    fanta_spec.add_spec_args(parser)
    cli_args.add_vocab_output_args(parser, "fanta_")
    return parser


def main(
    argv: list[str] | None = None,
) -> tuple[fanta_model.MantaModel, TokenFreqByLang, set[bytes], list[float], list[float]]:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    cfg = config_file.config_from_args(args, train.FantaConfig)
    if not args.data_spec:
        raise SystemExit("pass --data-spec configs/data/<spec>.yml")
    from common.data.spec import load_spec

    spec = load_spec(args.data_spec)
    sd = fanta_spec.build_spec_data(spec, fanta_spec.options_from_args(args), cfg.group_sample_size, cfg.seed)
    train_groups, eval_groups = sd.anchor_groups, sd.dev_groups
    print(
        f"data_spec={args.data_spec} hash={sd.spec_hash[:12]} anchor_groups={len(train_groups)} "
        f"text_languages={len(sd.text_by_lang)} dev_groups={len(eval_groups)}\n{cfg}\n"
    )
    trainer = train.FantaTrainer(cfg, train_groups, eval_groups=eval_groups, spec_data=sd)  # type: ignore[arg-type]
    model, token_freq, final_vocab, loss_trace, fairness_loss_trace = trainer.train()
    reporting.report_collapse(token_freq, final_vocab)
    reporting.report_fertility(reporting.fertility_by_lang(token_freq, train_groups))  # type: ignore[arg-type]

    device = next(model.parameters()).device
    sequences_by_lang = stability.sequences_by_lang_from_groups(train_groups)  # type: ignore[arg-type]

    induce_fn_by_lang = induce.induce_fn_by_lang(model, device, sequences_by_lang)
    reporting.report_stability(
        stability.stability_by_lang(induce_fn_by_lang, sequences_by_lang, seed=cfg.seed)  # type: ignore[arg-type]
    )

    vocab.report_and_save_vocab(token_freq, cfg.vocab_size, args.vocab_out, args.vocab_stats_out, args.vocab_preview)
    if cfg.output_dir:
        fanta_spec.write_training_result(sd, trainer, cfg, args.vocab_out)
    return model, token_freq, final_vocab, loss_trace, fairness_loss_trace


if __name__ == "__main__":
    main()
