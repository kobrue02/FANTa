"""Backfill token_parity_gm and token_parity_spread into existing evaluate.py JSONs, in place."""

import argparse
import json

from common.utils import config_file
from common.eval import parity


def backfill(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    updated = []
    skipped = []
    for key, entry in data.items():
        if key.startswith("_") or not isinstance(entry, dict):  # `_failed`, `_provenance`, ...
            continue
        if "token_parity_gm" in entry and "token_parity_spread" in entry:
            skipped.append(key)
            continue
        if "token_parity" not in entry:
            continue
        gm, spread = parity.anchor_invariant_parity(entry["token_parity"])
        entry["token_parity_gm"] = gm
        entry["token_parity_spread"] = spread
        updated.append(key)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"{path}: backfilled {len(updated)} entr{'y' if len(updated) == 1 else 'ies'}: {updated}")
    if skipped:
        print(f"{path}: already had it, left unchanged: {skipped}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backfill token_parity_gm and token_parity_spread into evaluate.py result JSONs."
    )
    parser.add_argument(
        "--input", type=str, nargs="+", required=True,
        help="Result JSON files, modified in place.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    for path in args.input:
        backfill(path)


if __name__ == "__main__":
    main()
