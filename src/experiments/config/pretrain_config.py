"""Builds pretraining YAMLs and checks every key against the target CLI's parser."""

import importlib
from dataclasses import dataclass
from typing import Any

import yaml

from scripts.mix import make_train_config as mtc


@dataclass(frozen=True)
class Kind:
    cli: str  # module with build_arg_parser
    wrapper: str  # sbatch script that runs it
    system: str  # make_train_config --system


KINDS = {
    "decoder_bpe": Kind("systems.pretraining.cli", "jobs/pretrain/pretraining.sh", "bpe"),
    "decoder_fanta": Kind("systems.pretraining.oov.cli", "jobs/pretrain/oov/pretraining.sh", "fanta_oov"),
}


def parser_dests(cli_module: str) -> set[str]:
    return {a.dest for a in importlib.import_module(cli_module).build_arg_parser()._actions} - {"help"}


def check_keys(kind: str, cfg: dict[str, Any]) -> None:
    """Raises ValueError listing every config key the target CLI does not define."""
    unknown = sorted(set(cfg) - parser_dests(KINDS[kind].cli) - {"config"})
    if unknown:
        raise ValueError(f"{kind}: config keys {unknown} are not flags of {KINDS[kind].cli}")


def build(kind: str, meta: dict[str, Any], *, name: str, shard_dir: str, output_dir: str, spec_path: str, vocab_json: str | None,
          params: dict[str, Any], project: str, overrides: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
    """Returns (config dict, header comment); steps = epochs x one epoch of the shards' tokens."""
    k = KINDS[kind]
    text = mtc.render(meta, k.system, name, shard_dir, vocab_json, params["model_size"], params["seq_len"], params["per_device_batch"],
                      params["grad_accum"], params["gpus"], params["lr"], params["warmup_ratio"], params.get("decoder", "768x6"),
                      params.get("oov_weight", 1.0), params.get("epochs", 1.0), params.get("beta2", 0.95), spec_path)
    cfg = yaml.safe_load(text)
    cfg["output_dir"] = output_dir
    cfg["run_name"] = name
    cfg["wandb_project"] = project
    cfg.update(overrides or {})
    check_keys(kind, cfg)
    return cfg, "\n".join(mtc.identity_comments(meta)) + "\n"
