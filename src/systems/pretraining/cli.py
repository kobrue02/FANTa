"""CLI for systems.pretraining.train.train: every TrainConfig field becomes a `--flag`."""

import argparse

from common.utils import config_file

from systems.pretraining import train


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pretrain a TransformerLM over packed token shards (see systems.pretraining.data_prep)."
    )
    config_file.add_dataclass_fields(parser, train.TrainConfig)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    cfg = config_file.config_from_args(args, train.TrainConfig)
    if not cfg.shard_dir:
        raise SystemExit("--shard-dir is required (output of a prior data_prep.py run)")
    train.train(cfg)


if __name__ == "__main__":
    main()
