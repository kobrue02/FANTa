"""Run the morphology metrics for every tokenizer except claude_tokenizer (uncomputable) in one process."""

import argparse
import importlib.util
import json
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

_EXCLUDED_SYSTEMS = {
    "claude_tokenizer": "count_tokens API has no token spans; see systems/tokenization/"
    "claude_tokenizer/evaluate.py's own module docstring",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the morphology eval for all configured tokenizers in one process.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-c", "--config", required=True,
        help="YAML listing the systems and output paths.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-evaluate systems whose output already exists.",
    )
    return parser


def _reusable(path: str) -> bool:
    """Reuse a per-system file only if its provenance records the held-out protocol; older ones hold LEAK-6 numbers."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            prov = json.load(f).get("_provenance") or {}
    except (OSError, ValueError):
        return False
    return ((prov.get("eval") or {}).get("morphology_protocol") or {}).get("protocol") == "heldout"


def run_morphology_all(cfg: dict[str, Any], force: bool = False) -> tuple[list[str], dict[str, str]]:
    """Return (per_system_paths, failed); a failing system is recorded and the others still run."""
    output_dir = cfg.get("output_dir", "output/results")
    morphology_gold_dir = cfg["morphology_gold_dir"]
    # per-system evaluate.py scripts don't create output_dir
    os.makedirs(output_dir, exist_ok=True)
    per_system_paths: list[str] = []
    failed: dict[str, str] = {}
    for entry in cfg["systems"]:
        name = entry["name"]
        if name in _EXCLUDED_SYSTEMS:
            raise ValueError(
                f"{name!r} can't be scored here: {_EXCLUDED_SYSTEMS[name]}; "
                "remove it from this config's systems list"
            )
        # label can override name when one system is dispatched twice (e.g. two fanta variants)
        label = entry.get("label", name)
        output_path = f"{output_dir}/{label}_morphology.json"
        if not force and _reusable(output_path):
            print(f"=== {label}: {output_path} already exists (held-out protocol), skipping (pass --force to redo) ===")
            per_system_paths.append(output_path)
            continue
        print(f"=== evaluating {label} (dispatch={name}, morphology_gold_dir={morphology_gold_dir}) ===")
        try:
            evaluate_cli.main([
                name,
                *entry.get("args", []),
                *(["--result-key", label] if label != name else []),
                "--morphology-gold-dir", morphology_gold_dir,
                "--output", output_path,
            ])
            per_system_paths.append(output_path)
        except Exception as e:  # noqa: BLE001  one system failing must not abort the rest
            print(f"  {label}: FAILED: {e}")
            failed[label] = str(e)
    return per_system_paths, failed


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    per_system_paths, failed = run_morphology_all(cfg, force=args.force)

    output_dir = cfg.get("output_dir", "output/results")
    combined_output = cfg.get("combined_output", f"{output_dir}/morphology_all.json")
    combine_eval_results.combine_and_record_failed(per_system_paths, failed, combined_output)


if __name__ == "__main__":
    main()
