"""Spec-driven data loading and provenance for the non-FANTA tokenizer CLIs."""

import argparse
import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

from common.wandb_utils import tracking
from common.utils.run_info import PROVENANCE_SUFFIX
from common.data.spec import cache as spec_cache
from common.data.spec import loader
from common.data.spec.checks import validate
from common.data.spec.schema import DataSpec, load_spec

TRAIN_ROLE = "tokenizer_train_text"
TUNING_ROLE = "tuning_dev"
ANCHOR_ROLE = "tokenizer_train_anchor"


@dataclass
class SpecData:
    """Train groups, dev groups, spec and load reports of a spec-driven CLI."""

    spec: DataSpec
    train_groups: list[dict[str, Any]]
    eval_groups: list[dict[str, Any]] | None
    dev_role: str | None
    reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    volume: dict[str, Any] = field(default_factory=dict)  # document, byte and language totals


def add_spec_args(parser: argparse.ArgumentParser, dev_role: str | None = TUNING_ROLE) -> None:
    """Adds the data-spec, role and cache flags."""
    parser.add_argument("--data-spec", type=str, default=None, metavar="SPEC_YML", help="Data spec YAML (configs/data/*.yml).")
    parser.add_argument("--data-role", type=str, default=TRAIN_ROLE, help="Spec role to train on.")
    parser.add_argument("--data-dev-role", type=str, default=dev_role, help="Spec role used as dev/eval groups ('' = none).")
    parser.add_argument("--data-cache-dir", type=str, default=None,
                        help="Sample cache of the vocabulary extraction (vocab_harvest role only).")
    parser.add_argument("--data-fill-cache", action="store_true", help="Stream and cache languages missing from --data-cache-dir.")
    parser.add_argument("--data-extra-role", type=str, default=None,
                        help="Comma-separated spec roles appended to the training groups.")
    parser.add_argument("--data-extra-repeat", type=int, default=1, help="Repeat factor of the --data-extra-role groups.")


def _volume(report: dict[str, Any]) -> dict[str, Any]:
    """Returns the data totals of a load report."""
    langs = {lang for per in report["languages"].values() for lang in per}
    return {"final/data_docs": sum(report["items"].values()), "final/data_bytes": sum(sum(p.values()) for p in report["bytes"].values()),
            "final/data_languages": len(langs),
            "parts": {part: {"docs": n, "bytes": sum(report["bytes"].get(part, {}).values()), "ranges": report["ranges"].get(part, {})}
                      for part, n in report["items"].items()}}


def _harvest_role_data(spec: DataSpec, args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Returns train groups and load report of the vocab_harvest role, using the extraction's sampler and cache."""
    from scripts.data_prep import extract_fanta_vocab as hv

    cache_dir = os.path.expandvars(args.data_cache_dir) if args.data_cache_dir else None
    report: dict[str, Any] = {"role": args.data_role, "items": {}, "languages": {}, "bytes": {}, "ranges": {}}
    groups: list[dict[str, Any]] = []
    for lang in hv.role_languages(spec, args.data_role):
        s = hv.language_sample(spec, args.data_role, lang, cache_dir=cache_dir,
                               require_cache=bool(cache_dir) and not args.data_fill_cache)
        groups.extend({lang: d} for d in s["docs"])
        for part, p in s["parts"].items():
            report["items"][part] = report["items"].get(part, 0) + p["docs"]
            report["languages"].setdefault(part, {})[lang] = p["docs"]
            report["bytes"].setdefault(part, {})[lang] = p["bytes"]
            if p["range"]:
                report["ranges"].setdefault(part, {})[lang] = p["range"]
    return groups, report


def _load_role(spec: DataSpec, role: str, **load_kwargs: Any) -> loader.RoleData:
    """Loads a role from the spec cache if set, else streams it (which can run out of memory for many languages)."""
    cache_dir = os.environ.get("SPEC_CACHE_DIR", "")
    if cache_dir:
        return spec_cache.load_role_cached(spec, role, cache_dir)
    return loader.load_role(spec, role, None, validate_spec=False, **load_kwargs)


def load_spec_data(args: argparse.Namespace, **load_kwargs: Any) -> SpecData:
    """Loads the train and dev roles of args.data_spec.

    Args:
        load_kwargs: passed to loader.iter_role; tests inject streams here.
    """
    spec = load_spec(args.data_spec)
    validate(spec).raise_if_errors()
    load_kwargs.setdefault("order", "by_language")  # one open stream at a time
    if args.data_role == "vocab_harvest":
        groups, train_report = _harvest_role_data(spec, args)
    else:
        train = _load_role(spec, args.data_role, **load_kwargs)
        groups, train_report = list(train.groups()), train.report.to_dict()
    reports = {args.data_role: train_report}
    for role in [r for r in (getattr(args, "data_extra_role", None) or "").split(",") if r]:
        extra = _load_role(spec, role, **load_kwargs)
        extra_groups = list(extra.groups())
        groups.extend(extra_groups * max(1, getattr(args, "data_extra_repeat", 1)))
        reports[role] = extra.report.to_dict()
    dev = None
    if args.data_dev_role:
        dev_data = _load_role(spec, args.data_dev_role, **load_kwargs)
        dev, reports[args.data_dev_role] = list(dev_data.groups()), dev_data.report.to_dict()
    return SpecData(spec, groups, dev, args.data_dev_role or None, reports, _volume(train_report))


def load_data(args: argparse.Namespace, system: str) -> tuple[list[Any], list[Any] | None, SpecData | None]:
    """Returns (train_groups, eval_groups, SpecData) from the data spec."""
    if getattr(args, "data_spec", None):
        data = load_spec_data(args)
        print(f"data spec {data.spec.name!r}: {len(data.train_groups)} train groups ({args.data_role}), "
              f"{len(data.eval_groups or [])} dev groups ({args.data_dev_role or 'none'})")
        return data.train_groups, data.eval_groups, data
    raise SystemExit(f"{system}: pass --data-spec configs/data/<spec>.yml")


def start_run(kind: str, cfg: Any, args: argparse.Namespace, data: SpecData | None, extra: dict[str, Any] | None = None) -> tracking.Run:
    """Starts the tracking run that the trainer logs into."""
    config = {**dataclasses.asdict(cfg), **(extra or {})}
    if data is not None:
        config["data_role"] = args.data_role
        config["data_dev_role"] = args.data_dev_role
    return tracking.init_run(kind, config, key=cfg.run_name or (data.spec.name if data else kind), spec=data.spec if data else None,
                             spec_role=args.data_role if data else None, project=cfg.wandb_project, name=cfg.run_name or None,
                             use_wandb=cfg.use_wandb)


def finish(kind: str, cfg: Any, args: argparse.Namespace, data: SpecData | None, run: tracking.Run, token_freq: Any,
           vocab_out: str | None, payload: dict[str, Any] | None = None) -> str | None:
    """Writes the provenance sidecar and returns its path, or None without output_dir."""
    tracking.log_artifact_refs(run, tokenizer_checkpoint=cfg.output_dir or None, vocab_json=vocab_out or None)
    if data is not None:
        run.log({k: v for k, v in data.volume.items() if k != "parts"})
        if run.enabled:
            for k, v in data.volume.items():
                if k != "parts":
                    run.wandb_run.summary[k] = v
    if not cfg.output_dir:
        return None
    body = {
        "system": kind, "vocab_size": cfg.vocab_size, "checkpoint": cfg.output_dir, "vocab_json": vocab_out or None,
        "config": dataclasses.asdict(cfg), "num_languages": len(token_freq) if token_freq is not None else None,
        "data": None if data is None else {"role": args.data_role, "dev_role": args.data_dev_role, "load_reports": data.reports,
                                           "cache_dir": getattr(args, "data_cache_dir", None)},
        "final": None if data is None else data.volume,
        "data_source_legacy": None if data is not None else getattr(args, "data_source", None), **(payload or {}),
    }
    path = cfg.output_dir + PROVENANCE_SUFFIX
    prov = tracking.result_provenance(data.spec if data else None, args.data_role if data else None,
                                      checkpoint=cfg.output_dir, vocab_json=vocab_out or None, run=run)
    tracking.write_result_json(path, body, prov, run)
    print(f"wrote {path}")
    return path
