"""Parses emitted commands with the real argparse parser of the target module."""

import argparse
import copy
import importlib
import os
from typing import Any
from unittest import mock

from common.utils import config_file


ORIG_CONFIG_PARSE = config_file.parse_args_with_config


class Captured(Exception):
    def __init__(self, parser: argparse.ArgumentParser, via_config: bool):
        self.parser, self.via_config = parser, via_config


def capture_parser(module: str, monkeypatch: Any) -> tuple[argparse.ArgumentParser, bool]:
    mod = importlib.import_module(module)

    def via_config(parser: argparse.ArgumentParser, argv: Any = None) -> Any:
        raise Captured(parser, True)

    def plain(self: argparse.ArgumentParser, *a: Any, **k: Any) -> Any:
        raise Captured(self, False)

    with monkeypatch.context() as mp:
        mp.setattr(config_file, "parse_args_with_config", via_config)
        mp.setattr(argparse.ArgumentParser, "parse_args", plain)
        mp.setattr(argparse.ArgumentParser, "parse_known_args", plain)
        mp.setattr("sys.argv", ["prog"])
        for call in (lambda: mod.main([]), lambda: mod.main()):
            try:
                call()
            except Captured as c:
                return c.parser, c.via_config
            except TypeError:
                continue
            except SystemExit:
                break
    raise AssertionError(f"{module}.main never built an argparse parser")


def strict_parse(parser: argparse.ArgumentParser, via_config: bool, argv: list[str], what: str) -> argparse.Namespace:
    parser = copy.deepcopy(parser)
    parser.allow_abbrev = False

    def fail(message: str) -> None:
        raise AssertionError(f"{what}: {message}\n  argv: {' '.join(argv)}")

    parser.error = fail  # type: ignore[method-assign]
    try:
        with mock.patch.dict(os.environ):
            if via_config:
                return ORIG_CONFIG_PARSE(parser, argv)
            return parser.parse_args(argv)
    except (ValueError, SystemExit) as e:
        raise AssertionError(f"{what}: {e}\n  argv: {' '.join(argv)}") from e


TRAIN = {"fanta": "systems.tokenization.fanta.cli", "bpe": "systems.tokenization.bpe.cli"}

WRAPPERS = {
    "jobs/prep/extract_fanta_vocab.sh": "scripts.data_prep.extract_fanta_vocab",
    "jobs/pretrain/pretraining.sh": "systems.pretraining.cli",
    "jobs/pretrain/oov/pretraining.sh": "systems.pretraining.oov.cli",
}


def target_of(argv: list[str]) -> tuple[str | None, list[str]]:
    if argv[0] == "python3" and argv[1] == "-m":
        return argv[2], argv[3:]
    if argv[0] == "python3" and argv[1] == "src/train.py":
        return TRAIN[argv[2]], argv[3:]
    if argv[0] == "python3" and argv[1] == "src/evaluate.py":
        return f"systems.tokenization.{argv[2]}.evaluate", argv[3:]
    if argv[0] in WRAPPERS:
        assert os.path.exists(argv[0]), f"wrapper {argv[0]} does not exist"
        return WRAPPERS[argv[0]], argv[1:]
    return None, argv[1:]


def check_argv(argv: list[str], monkeypatch: Any, cache: dict[str, Any]) -> None:
    module, args = target_of(argv)
    if module is None:
        return
    if module not in cache:
        cache[module] = capture_parser(module, monkeypatch)
    parser, via_config = cache[module]
    strict_parse(parser, via_config, args, module)
