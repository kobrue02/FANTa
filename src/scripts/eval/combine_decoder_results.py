"""Merge multiple cli_lm_eval JSON files into one comparison keyed by label, then task."""

import argparse
import json
from typing import Any

from common.utils import config_file


def combine_decoder_results(paths: list[str]) -> dict[str, dict[str, Any]]:
    """Return {label: {task: result}}; raises ValueError if a file lacks a "results" key."""
    combined: dict[str, dict[str, Any]] = {}
    sources_by_key: dict[tuple[str, str], str] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        label = record["label"]
        results = record.get("results")
        if results is None:
            raise ValueError(
                f"{path}: record has no 'results' key; not a recognized "
                "systems.pretraining.cli_lm_eval output file (re-run eval after "
                "the --label/--results wrapper was added, see cli_lm_eval.py's docstring)"
            )
        for benchmark, result in results.items():
            if str(benchmark).startswith("_"):  # bookkeeping keys, never a benchmark
                continue
            full_key = (label, benchmark)
            if full_key in sources_by_key:
                print(
                    f"warning: (label={label!r}, benchmark={benchmark!r}) appears in more than one "
                    f"input file ({sources_by_key[full_key]!r} and {path!r}); keeping the later one ({path!r})"
                )
            combined.setdefault(label, {})[benchmark] = result
            sources_by_key[full_key] = path
    return combined


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge cli_lm_eval result JSONs, keyed by label and task."
    )
    parser.add_argument(
        "--input", type=str, nargs="+", required=True,
    )
    parser.add_argument("--output", type=str, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    combined = combine_decoder_results(args.input)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    n_records = sum(len(v) for v in combined.values())
    print(f"wrote {len(combined)} label(s) / {n_records} benchmark record(s) to {args.output}")


if __name__ == "__main__":
    main()
