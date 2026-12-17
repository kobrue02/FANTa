"""Shared -c/--config YAML support for the CLI entry points."""

import argparse
import dataclasses
import sys
from typing import TypeVar

import yaml

from common.wandb_utils import run_logging as wandb_logging

T = TypeVar("T")


def load_yaml_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def add_dataclass_fields(parser: argparse.ArgumentParser, config_cls: type, help_overrides: dict[str, str] | None = None) -> None:
    """Add one --flag per dataclass field with a plain default, so a CLI cannot drift from its config."""
    help_overrides = help_overrides or {}
    for field in dataclasses.fields(config_cls):
        if field.default is dataclasses.MISSING:
            continue
        flag = "--" + field.name.replace("_", "-")
        help_text = f"({config_cls.__name__}.{field.name}, default: {field.default})"
        if field.name in help_overrides:
            help_text = f"{help_overrides[field.name]} {help_text}"
        if field.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default, help=help_text)
        else:
            parser.add_argument(flag, type=field.type, default=field.default, help=help_text)


def config_from_args(args: argparse.Namespace, config_cls: type[T]) -> T:
    """Build `config_cls` from a Namespace, ignoring attributes that are not its fields."""
    names = {f.name for f in dataclasses.fields(config_cls)}  # type: ignore[arg-type]
    return config_cls(**{k: v for k, v in vars(args).items() if k in names})


def parse_args_with_config(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse with -c/--config support, checking required flags after the YAML values are merged."""
    argv = sys.argv[1:] if argv is None else list(argv)

    parser.add_argument(
        "-c", "--config", type=str, default=None,
        help="YAML file of flag defaults (keys are dest names); explicit flags override it",
    )

    wandb_logging.add_wandb_args(parser)

    required_dests = [a.dest for a in parser._actions if getattr(a, "required", False)]
    for action in parser._actions:
        if action.required:
            action.required = False

    args = parser.parse_args(argv)
    wandb_logging.apply_wandb_args(args)

    if args.config:
        yaml_values = load_yaml_config(args.config)
        by_dest = {a.dest: a for a in parser._actions}
        unknown_keys = set(yaml_values) - set(by_dest)
        if unknown_keys:
            raise ValueError(
                f"{args.config}: unknown key(s) {sorted(unknown_keys)}; not a flag this "
                f"command recognizes (expected some of {sorted(by_dest)})"
            )
        explicitly_passed = {
            dest for dest, action in by_dest.items()
            if dest != "config" and any(opt in argv for opt in action.option_strings)
        }

        for key, value in yaml_values.items():
            if key in explicitly_passed:
                continue
            action = by_dest[key]
            is_append = type(action).__name__ == "_AppendAction"

            if isinstance(value, list) and not is_append:
                flag = action.option_strings[-1] if action.option_strings else key
                raise ValueError(
                    f"{args.config}: key {key!r} is a YAML list, but {flag} expects a "
                    "single value (e.g. a comma-separated string for flags like "
                    "--langs/--lang-pairs/--benchmark); only flags repeatable on the "
                    "command line (action='append', e.g. --prompt) take a YAML list"
                )

            if action.choices is not None:
                check_values = value if is_append else [value]
                bad = [v for v in check_values if v not in action.choices]
                if bad:
                    raise ValueError(
                        f"{args.config}: key {key!r} has invalid value(s) {bad}; "
                        f"choices are {list(action.choices)}"
                    )

            if action.type is not None and value is not None and not is_append:
                try:
                    # The argparse stub also covers FileType, but every type= here is a plain callable.
                    value = action.type(value)  # type: ignore[operator]
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        f"{args.config}: key {key!r}={value!r} isn't a valid "
                        f"{action.type.__name__}; {e}"  # type: ignore[union-attr]
                    )

            setattr(args, key, value)

    missing = [dest for dest in required_dests if getattr(args, dest, None) is None]
    if missing:
        raise SystemExit(
            f"missing required value(s) for {missing}; pass on the command line or "
            "set in the YAML file given via --config"
        )
    return args
