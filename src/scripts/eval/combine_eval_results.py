"""Merge multiple evaluate.py JSON files into one comparison keyed by tokenizer or model name."""

import argparse
import json
from typing import Any

from common.utils import config_file


def combine_results(paths: list[str], provenance_out: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the merged results, with "_failed" for entries that only failed.

    Args:
        provenance_out: Collects each input file's `_provenance` block.
    """
    combined: dict[str, Any] = {}
    failed: dict[str, Any] = {}
    sources_by_key: dict[str, str] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for key, value in data.items():
            if key == "_failed":
                failed.update(value)
                continue
            if key.startswith("_"):
                if key == "_provenance" and provenance_out is not None:
                    provenance_out[path] = value
                continue
            if key.startswith("_"):
                continue
            if key in combined:
                print(
                    f"warning: {key!r} appears in more than one input file "
                    f"({sources_by_key[key]!r} and {path!r}); keeping the later one ({path!r})"
                )
            combined[key] = value
            sources_by_key[key] = path

    # Success anywhere wins over an outdated "_failed" elsewhere.
    stale_failures = [k for k in failed if k in combined]
    for key in stale_failures:
        del failed[key]
    if stale_failures:
        print(f"note: {len(stale_failures)} entr{'y' if len(stale_failures) == 1 else 'ies'} "
              f"recorded as failed in one input file but succeeded in another, kept as successful: {stale_failures}")

    missing_renyi = [k for k, v in combined.items() if not v.get("renyi")]
    if missing_renyi:
        plural = "y" if len(missing_renyi) == 1 else "ies"
        print(
            f"note: {len(missing_renyi)} entr{plural} have no renyi/gini (genuinely unavailable "
            f"from their own source, not zero; see that evaluate.py's own docstring): {missing_renyi}"
        )

    if failed:
        combined["_failed"] = failed
    return combined


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge evaluate.py result JSONs into one comparison."
    )
    parser.add_argument(
        "--input", type=str, nargs="+", required=True,
    )
    parser.add_argument("--output", type=str, required=True)
    return parser


def combine_and_record_failed(per_system_paths: list[str], failed: dict[str, str], combined_output: str) -> None:
    """Combine the result files into `combined_output` and record failed systems under "_failed"."""
    if not per_system_paths:
        print(f"no systems succeeded ({len(failed)} failed); nothing to combine: {failed}")
        return

    main(["--input", *per_system_paths, "--output", combined_output])
    if failed:
        with open(combined_output, encoding="utf-8") as f:
            combined = json.load(f)
        combined.setdefault("_failed", {}).update(failed)
        with open(combined_output, "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2)
        print(f"note: {len(failed)} system(s) failed, recorded under _failed in {combined_output}: {failed}")
    print(f"wrote combined results for {len(per_system_paths)} system(s) to {combined_output}")


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    sources: dict[str, Any] = {}
    combined = combine_results(args.input, sources)
    from common.wandb_utils import tracking

    tracking.write_result_json(args.output, combined, tracking.result_provenance(extra={"combined_from": sources}))
    n = len(combined) - (1 if "_failed" in combined else 0)  # _provenance is added on write, not in `combined`
    print(f"wrote {n} tokenizer entries to {args.output}")


if __name__ == "__main__":
    main()
