"""CLI for train_oov, with one `--flag` per TrainOovConfig field."""

import argparse

from common.utils import config_file

from systems.pretraining.oov import train as train_oov


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pretrain FantaWithByteDecoderModel over shards prepped with --oov-bytes-cap."
    )
    config_file.add_dataclass_fields(parser, train_oov.TrainOovConfig)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    cfg = config_file.config_from_args(args, train_oov.TrainOovConfig)
    if not cfg.shard_dir:
        raise SystemExit("--shard-dir is required (output of a data_prep.py run with --oov-bytes-cap)")
    train_oov.train_oov(cfg)


if __name__ == "__main__":
    main()
