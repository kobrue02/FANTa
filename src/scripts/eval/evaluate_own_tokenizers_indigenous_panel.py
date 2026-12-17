"""Run the indigenous-panel evaluation for each of this project's own tokenizers in one process."""

import argparse
import importlib.util
import os
import pathlib
import types
from typing import Any

import yaml

from scripts.eval import combine_eval_results

# Not a plain `import evaluate`, which collides with HuggingFace's PyPI package.
_EVALUATE_CLI_PATH = pathlib.Path(__file__).resolve().parents[2] / "evaluate.py"
_evaluate_cli_spec = importlib.util.spec_from_file_location("_evaluate_cli", _EVALUATE_CLI_PATH)
# spec_from_file_location/.loader are typed Optional, but the path is fixed.
evaluate_cli: types.ModuleType = importlib.util.module_from_spec(_evaluate_cli_spec)  # type: ignore[arg-type]
_evaluate_cli_spec.loader.exec_module(evaluate_cli)  # type: ignore[union-attr]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the indigenous panel eval for all configured tokenizers in one process.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-c", "--config", required=True,
        help="YAML listing the systems and output paths.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-evaluate systems whose output already exists.",
    )
    return parser


def run_own_tokenizers_indigenous_panel(
    cfg: dict[str, Any], force: bool = False
) -> tuple[list[str], dict[str, str]]:
    """Return (per_system_paths, failed); a failing system is recorded and the others still run."""
    output_dir = cfg.get("output_dir", "output/results")
    per_system_paths: list[str] = []
    failed: dict[str, str] = {}
    for entry in cfg["systems"]:
        name = entry["name"]
        output_path = f"{output_dir}/{name}_indigenous_panel.json"
        if not force and os.path.exists(output_path):
            print(f"=== {name}: {output_path} already exists, skipping (pass --force to redo) ===")
            per_system_paths.append(output_path)
            continue
        print(f"=== evaluating {name} on indigenous_panel ===")
        try:
            evaluate_cli.main([
                name,
                "--checkpoint", entry["checkpoint"],
                "--eval-data-source", "indigenous_panel",
                "--output", output_path,
                "--result-key", name,
                *entry.get("extra_args", []),
            ])
            per_system_paths.append(output_path)
        except Exception as e:  # noqa: BLE001  one system failing must not abort the rest
            print(f"  {name}: FAILED: {e}")
            failed[name] = str(e)
    return per_system_paths, failed


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    per_system_paths, failed = run_own_tokenizers_indigenous_panel(cfg, force=args.force)

    output_dir = cfg.get("output_dir", "output/results")
    combined_output = cfg.get("combined_output", f"{output_dir}/own_tokenizers_indigenous_panel.json")
    combine_eval_results.combine_and_record_failed(per_system_paths, failed, combined_output)


if __name__ == "__main__":
    main()
