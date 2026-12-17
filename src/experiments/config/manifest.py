"""Loads, validates and hashes the experiment manifest."""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

KINDS = ("real", "smoke")
JOB_TYPES = (
    "seg_train", "bpe_train", "sweep_agent", "tok_eval", "tok_eval_cpu", "harvest_cache", "harvest", "waiter", "launcher", "merge",
    "decoder", "bpb_eval", "lm_eval",
)
RESOURCE_KEYS = {"partition", "time", "gpus", "cpus", "mem", "resubmits"}
PATH_KEYS = ("state_root", "ckpt_root", "vocab_root", "results_root", "data_root", "logs_root", "harvest_cache")
TOP_KEYS = {
    "id", "kind", "description", "env_defaults", "paths", "data", "resources", "sweep", "segmenter", "grid", "tokenizer_eval", "metrics",
    "gates", "finalists", "pretrain", "evals", "confirm", "stretch_2p6b", "wandb", "waiters", "slurm", "vs_sweep",
}
SECTION_KEYS: dict[str, set[str]] = {
    "data": {"spec", "derive", "plan", "morphology_gold_dir", "spec_cache"},
    "sweep": {"enabled", "template", "base_config", "base_overrides", "agents", "count_per_agent", "sweep_path", "objective"},
    "segmenter": {"base_config", "overrides", "weights_from_sweep"},
    "grid": {"lambda_morph", "anchor_fraction", "seeds", "curriculum", "bpe_reference", "morph_modes", "ablations", "extra_seeds"},
    "tokenizer_eval": {"parts", "morphology_protocol", "morphscore"},
    "finalists": {"harvest_vocab_size", "oov_bytes_cap", "bpe_in_stage"},
    "pretrain": {"systems", "decoder"},
    "evals": {"bpb_sources", "lm_eval", "sib"},
    "confirm": {"seeds", "models", "fanta_rank", "extra_fanta_ranks", "ablation", "extra_ablations"},
    "stretch_2p6b": {"enabled", "note"},
    "wandb": {"entity", "projects"},
    "waiters": {"poll_seconds", "max_idle_hours", "resubmit_margin_seconds"},
    "slurm": {"mail_type"},
}
GATES = ("G0a_i", "G0a", "G0b", "G1")
CONSTRAINT_KEYS = {"name", "metric", "compare", "op", "value"}
COMPARES = ("absolute", "ratio_to_reference", "diff_to_reference")
OPS = (">=", "<=", ">", "<")
METRIC_KEYS = {"file", "path", "agg"}
AGGS = ("none", "mean", "count_positive", "min", "max", "p10", "p90", "max_over_min", "max_over_median", "per_kb")  # aggregations over the values a `*` path collects ("none": exactly one value; per_kb: 1024 / value)
# computed by experiments.gates.morph_metrics, usable in gate rules
DERIVED_METRICS = ("morph_f1_all", "morph_f1_outside_mix", "morph_languages_in_mix", "morph_languages_outside_mix", "morphscore_all", "morphscore_outside_mix",
                   "morph_med_all", "morph_med_outside_mix", "morph_precision_all", "morph_precision_outside_mix", "morph_recall_all", "morph_recall_outside_mix")
SYSTEM_MODELS = {"bpe": ("decoder",), "fanta": ("decoder",)}


class ManifestError(ValueError):
    """The manifest is malformed; the message lists every problem."""


@dataclass(frozen=True)
class Manifest:
    raw: dict[str, Any]
    path: str
    hash: str
    env: dict[str, str] = field(default_factory=dict)  # variables used for ${VAR} expansion

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def id(self) -> str:
        return self.raw["id"]

    @property
    def smoke(self) -> bool:
        return self.raw["kind"] == "smoke"

    def path_of(self, key: str) -> str:
        return self.raw["paths"][key]

    def resources(self, job_type: str) -> dict[str, Any]:
        vs = self.raw.get("vs_sweep")  # the vs_sweep block carries the resources of its own job types
        if vs and job_type not in self.raw["resources"] and job_type in (vs.get("resources") or {}):
            return vs["resources"][job_type]
        return self.raw["resources"][job_type]


def expand(value: Any, env: dict[str, str]) -> Any:
    """Expands ${VAR} and $VAR in every string of a nested structure; unknown variables are errors."""
    if isinstance(value, str):
        def sub(m: re.Match[str]) -> str:
            name = m.group(1) or m.group(2)
            if name not in env:
                raise ManifestError(f"unknown variable ${{{name}}} (set it in the shell or in env_defaults)")
            return env[name]
        return re.sub(r"\$\{(\w+)\}|\$(\w+)", sub, value)
    if isinstance(value, dict):
        return {k: expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, env) for v in value]
    return value


def manifest_hash(raw: dict[str, Any]) -> str:
    """Returns the sha256 of the expanded manifest, excluding the description."""
    body = {k: v for k, v in raw.items() if k != "description"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _unknown(d: Any, allowed: set[str], where: str, errors: list[str]) -> None:
    if not isinstance(d, dict):
        errors.append(f"{where}: expected a mapping")
        return
    for k in sorted(set(d) - allowed):
        errors.append(f"{where}: unknown key {k!r} (allowed: {sorted(allowed)})")


def _rules(g: Any, where: str, errors: list[str], metrics: dict[str, Any]) -> None:
    for i, c in enumerate(g.get("constraints", [])):
        _unknown(c, CONSTRAINT_KEYS, f"{where}.constraints[{i}]", errors)
        if not isinstance(c, dict):
            continue
        missing = CONSTRAINT_KEYS - set(c)
        if missing:
            errors.append(f"{where}.constraints[{i}]: missing {sorted(missing)}")
        if c.get("compare") not in COMPARES:
            errors.append(f"{where}.constraints[{i}]: compare must be one of {COMPARES}")
        if c.get("op") not in OPS:
            errors.append(f"{where}.constraints[{i}]: op must be one of {OPS}")
        if c.get("metric") not in metrics and c.get("metric") not in DERIVED_METRICS:
            errors.append(f"{where}.constraints[{i}]: metric {c.get('metric')!r} is not in `metrics`")
    items = [("rank_by", g.get("rank_by"))] + [(f"tie_break[{i}]", t) for i, t in enumerate(g.get("tie_break", []))]
    for key, item in items:
        if not isinstance(item, dict) or (item.get("metric") not in metrics and item.get("metric") not in DERIVED_METRICS) or item.get("direction") not in ("min", "max"):
            errors.append(f"{where}.{key}: needs metric (in `metrics`) and direction min|max")


def spec_cache_of(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Returns the spec-cache block if enabled, else None."""
    sc = raw["data"].get("spec_cache")
    return sc if sc and sc.get("enabled") else None


def morph_modes_of(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Returns the morph_mode comparison block if enabled, else None."""
    mm = raw["grid"].get("morph_modes")
    return mm if mm and mm.get("enabled") else None


def ablations_of(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Returns the loss-term ablation block if enabled, else None."""
    ab = raw["grid"].get("ablations")
    return ab if ab and ab.get("enabled") else None


def morphscore_of(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Returns the MorphScore settings if enabled, else None."""
    ms = raw["tokenizer_eval"].get("morphscore")
    if not ms or not ms.get("enabled"):
        return None
    return {"gold_dir": ms.get("gold_dir") or raw["data"]["morphology_gold_dir"], "protocol": ms["protocol"], "sources": ms["sources"]}


def validate(raw: dict[str, Any]) -> list[str]:
    """Returns every problem of an expanded manifest; empty means valid."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["manifest must be a mapping"]
    _unknown(raw, TOP_KEYS, "manifest", errors)
    for k in ("id", "kind", "paths", "data", "resources", "grid", "gates", "pretrain", "evals", "metrics"):
        if k not in raw:
            errors.append(f"manifest: missing section {k!r}")
    if errors:
        return errors
    if raw["kind"] not in KINDS:
        errors.append(f"kind must be one of {KINDS}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(raw["id"])):
        errors.append("id may only contain letters, digits, _ . -")
    for sec, allowed in SECTION_KEYS.items():
        if sec in raw:
            _unknown(raw[sec], allowed, sec, errors)
    _unknown(raw["paths"], set(PATH_KEYS), "paths", errors)
    for k in PATH_KEYS:
        if k not in raw["paths"]:
            errors.append(f"paths: missing {k!r}")
    if raw["kind"] == "smoke":
        if not str(raw["id"]).startswith("smoke_"):
            errors.append("a smoke manifest's id must start with 'smoke_'")
        for k in PATH_KEYS:
            if "smoke" not in str(raw["paths"].get(k, "")):
                errors.append(f"smoke manifest: paths.{k} must contain 'smoke' (outputs must not be mistakable for real ones)")
    elif "smoke" in str(raw["id"]) or any("smoke" in str(v) for v in raw["paths"].values()):
        errors.append("a real manifest must not use 'smoke' in its id or paths")
    extra_types: list[str] = []
    _ab = (raw.get("grid") or {}).get("ablations")  # ablation arms may name their own resource line
    if isinstance(_ab, dict) and _ab.get("enabled") is True and isinstance(_ab.get("arms"), dict):
        extra_types += [v["resource"] for v in _ab["arms"].values() if isinstance(v, dict) and isinstance(v.get("resource"), str)]
    sc = raw["data"].get("spec_cache")
    if sc is not None:
        _unknown(sc, {"enabled", "dir"}, "data.spec_cache", errors)
        if not isinstance(sc, dict) or not isinstance(sc.get("enabled"), bool):
            errors.append("data.spec_cache.enabled must be true or false")
        elif sc["enabled"]:
            if not sc.get("dir"):
                errors.append("data.spec_cache.dir is required when the cache is enabled")
            elif raw["kind"] == "smoke" and "smoke" not in str(sc["dir"]):
                errors.append("smoke manifest: data.spec_cache.dir must contain 'smoke' (the smoke run must not touch a real cache)")
            extra_types.append("data_cache")
            if "data_cache" not in raw["resources"]:
                errors.append("resources.data_cache is required when data.spec_cache is enabled")
    for jt in JOB_TYPES:
        r = raw["resources"].get(jt)
        if r is None:
            errors.append(f"resources: missing job type {jt!r}")
        elif set(r) != RESOURCE_KEYS:
            errors.append(f"resources.{jt}: keys must be exactly {sorted(RESOURCE_KEYS)}")
    _unknown(raw["resources"], set(JOB_TYPES) | set(extra_types), "resources", errors)
    for jt in extra_types:
        if jt in raw["resources"] and set(raw["resources"][jt]) != RESOURCE_KEYS:
            errors.append(f"resources.{jt}: keys must be exactly {sorted(RESOURCE_KEYS)}")
    for name, m in raw["metrics"].items():
        _unknown(m, METRIC_KEYS, f"metrics.{name}", errors)
        if isinstance(m, dict) and (m.get("agg") not in AGGS or "path" not in m or "file" not in m):
            errors.append(f"metrics.{name}: needs file, path and agg in {AGGS}")
    _unknown(raw["gates"], set(GATES), "gates", errors)
    for gname in ("G0a", "G0b"):
        g = raw["gates"].get(gname)
        if g is None:
            errors.append(f"gates: missing {gname}")
        else:
            _rules(g, f"gates.{gname}", errors, raw["metrics"])
    g = raw["grid"]
    for k in ("lambda_morph", "anchor_fraction", "seeds"):
        if not isinstance(g.get(k), list) or not g[k]:
            errors.append(f"grid.{k}: a non-empty list is required")
    for f in g.get("anchor_fraction", []):
        if not 0 <= float(f) <= 1:
            errors.append(f"grid.anchor_fraction: {f} outside [0, 1]")
    mm = g.get("morph_modes")
    if mm is not None:
        _unknown(mm, {"enabled", "lambda_morph", "anchor_fraction", "modes"}, "grid.morph_modes", errors)
        if not isinstance(mm.get("enabled"), bool):
            errors.append("grid.morph_modes.enabled must be true or false")
        elif mm["enabled"]:
            if mm.get("lambda_morph") not in g.get("lambda_morph", []) or mm.get("anchor_fraction") not in g.get("anchor_fraction", []):
                errors.append("grid.morph_modes: lambda_morph and anchor_fraction must name an existing grid cell (the pseudo arm is that cell, reused)")
            modes = mm.get("modes")
            if not isinstance(modes, dict) or not modes:
                errors.append("grid.morph_modes.modes must map each compared mode to {short, config}")
            else:
                for k, v in modes.items():
                    if k not in ("context", "both") or not isinstance(v, dict) or not re.fullmatch(r"[a-z]+", str(v.get("short", ""))):
                        errors.append(f"grid.morph_modes.modes.{k}: mode must be context|both with a lowercase `short` (and optional config)")
    ab = g.get("ablations")
    if ab is not None:
        _unknown(ab, {"enabled", "lambda_morph", "anchor_fraction", "arms"}, "grid.ablations", errors)
        if not isinstance(ab.get("enabled"), bool):
            errors.append("grid.ablations.enabled must be true or false")
        elif ab["enabled"]:
            if ab.get("lambda_morph") not in g.get("lambda_morph", []) or ab.get("anchor_fraction") not in g.get("anchor_fraction", []):
                errors.append("grid.ablations: lambda_morph and anchor_fraction must name an existing grid cell (the full arm is that cell, reused)")
            arms = ab.get("arms")
            if not isinstance(arms, dict) or not arms:
                errors.append("grid.ablations.arms must map each arm to {short, config, lambda_morph?, resource?}")
            else:
                shorts = []
                for k, v in arms.items():
                    if not isinstance(v, dict) or not re.fullmatch(r"[a-z0-9]+", str(v.get("short", ""))) or not isinstance(v.get("config"), dict) or not v["config"]:
                        errors.append(f"grid.ablations.arms.{k}: needs a lowercase alphanumeric `short` and a non-empty `config` mapping (FantaConfig keys)")
                        continue
                    _unknown(v, {"short", "config", "lambda_morph", "resource"}, f"grid.ablations.arms.{k}", errors)
                    shorts.append((v.get("lambda_morph", ab.get("lambda_morph")), v["short"]))
                    if v.get("lambda_morph", ab.get("lambda_morph")) not in g.get("lambda_morph", []):
                        errors.append(f"grid.ablations.arms.{k}: lambda_morph must be a grid value")
                    if "resource" in v:
                        if v["resource"] not in raw["resources"]:
                            errors.append(f"resources.{v['resource']} is required by grid.ablations.arms.{k}.resource")
                if len(set(shorts)) != len(shorts):
                    errors.append("grid.ablations.arms: `short` must be unique per base cell")
    es = g.get("extra_seeds")
    if es is not None:
        known = {f"m{lm:g}_a{af:g}" for lm in g.get("lambda_morph", []) for af in g.get("anchor_fraction", [])}
        if not isinstance(es, dict) or not all(isinstance(v, list) and v and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in v) for v in es.values()):
            errors.append("grid.extra_seeds: a mapping cell id -> non-empty list of extra seeds")
        else:
            for cell, seeds in es.items():
                if cell not in known and cell != f"m{(g.get('curriculum') or {}).get('lambda_morph', 0):g}_curr":
                    errors.append(f"grid.extra_seeds.{cell}: not a grid cell (known: {sorted(known)})")
                if set(seeds) & set(g.get("seeds", [])):
                    errors.append(f"grid.extra_seeds.{cell}: seeds {sorted(set(seeds) & set(g['seeds']))} are already grid seeds")
    cur = g.get("curriculum", {})
    if cur.get("enabled") and len(cur.get("schedule", [])) < 2:
        errors.append("grid.curriculum.schedule: at least two points")
    for system, models in raw["pretrain"].get("systems", {}).items():
        bad = set(models) - set(SYSTEM_MODELS.get(system, ()))
        if system not in SYSTEM_MODELS or bad:
            errors.append(f"pretrain.systems.{system}: models {sorted(bad)} not available (allowed: {SYSTEM_MODELS.get(system)})")
    if set(raw["pretrain"].get("systems", {})) != set(SYSTEM_MODELS):
        errors.append(f"pretrain.systems must define exactly {sorted(SYSTEM_MODELS)}")
    for k in ("wandb", "waiters", "slurm"):
        if k not in raw:
            errors.append(f"manifest: missing section {k!r}")
    ms = raw.get("tokenizer_eval", {}).get("morphscore")
    if ms is not None:
        _unknown(ms, {"enabled", "gold_dir", "protocol", "sources"}, "tokenizer_eval.morphscore", errors)
        if not isinstance(ms, dict) or not isinstance(ms.get("enabled"), bool):
            errors.append("tokenizer_eval.morphscore.enabled must be true or false")
        elif ms["enabled"]:
            if ms.get("protocol") not in ("heldout", "legacy_all"):
                errors.append("tokenizer_eval.morphscore.protocol must be heldout or legacy_all")
            if not ms.get("sources"):
                errors.append("tokenizer_eval.morphscore.sources is required (comma separated gold source tags, or 'all')")
    if "waiters" in raw and not all(isinstance(raw["waiters"].get(k), int) and raw["waiters"][k] > 0 for k in ("poll_seconds", "max_idle_hours", "resubmit_margin_seconds")):
        errors.append("waiters: poll_seconds, max_idle_hours and resubmit_margin_seconds must be positive integers")
    if "wandb" in raw and not (isinstance(raw["wandb"].get("projects"), dict) and {"fanta", "bpe", "pretraining"} <= set(raw["wandb"]["projects"])):
        errors.append("wandb.projects must name fanta, bpe and pretraining")
    if 0 in raw.get("confirm", {}).get("seeds", []):
        errors.append("confirm.seeds must not contain 0 (stage 1 already uses seed 0: same labels and output directories)")
    models = raw.get("confirm", {}).get("models", [])
    if not (isinstance(models, list) and models and set(models) <= {"decoder"}):
        errors.append("confirm.models must be a non-empty list drawn from [decoder]")
    extra = raw.get("confirm", {}).get("extra_fanta_ranks", [])
    promote = int(raw.get("gates", {}).get("G0b", {}).get("promote", 1))
    if not (isinstance(extra, list) and all(isinstance(r, int) and 1 <= r <= promote for r in extra)):
        errors.append("confirm.extra_fanta_ranks must be a list of integers in 1..gates.G0b.promote")
    extra_abl = raw.get("confirm", {}).get("extra_ablations", [])
    if not (isinstance(extra_abl, list) and all(isinstance(a, dict) and set(a) == {"label", "tokenizer", "model", "config_overrides"} and a["tokenizer"] in ("bpe", "fanta")
                                               and a["model"] == "decoder" and isinstance(a["config_overrides"], dict) and a["label"] for a in extra_abl)):
        errors.append("confirm.extra_ablations: a list of {label, tokenizer: bpe|fanta, model: decoder, config_overrides: {...}}")
    elif len({(a["tokenizer"], a["label"]) for a in extra_abl}) != len(extra_abl):
        errors.append("confirm.extra_ablations: (tokenizer, label) must be unique")
    abl = raw.get("confirm", {}).get("ablation", {})
    if abl.get("enabled") and "placeholder" not in abl:
        errors.append("confirm.ablation.placeholder must be true/false (true: the owner has not chosen the target yet)")
    g1 = raw["gates"].get("G1")
    if g1 is None:
        errors.append("gates: missing G1")
    elif g1.get("direction") not in ("min", "max") or not g1.get("rank_column"):
        errors.append("gates.G1 needs rank_column (a report column, e.g. decoder.bpb_fineweb2) and direction min|max")
    if raw.get("stretch_2p6b", {}).get("enabled"):
        errors.append("stretch_2p6b.enabled: not implemented (2.6B FANTA is a stretch goal; disable it)")
    from experiments.config import vs_manifest

    vs_manifest.validate_block(raw, errors)
    return errors


def parse(raw: dict[str, Any], path: str = "<memory>", env: dict[str, str] | None = None) -> Manifest:
    """Validates and expands an in-memory manifest."""
    full_env = {**dict(raw.get("env_defaults") or {}), **(env if env is not None else {k: v for k, v in os.environ.items()})}
    # env_defaults only fill what the shell leaves unset
    for k, v in (raw.get("env_defaults") or {}).items():
        full_env[k] = (env if env is not None else os.environ).get(k, v)
    expanded = expand(raw, full_env)
    errors = validate(expanded)
    if errors:
        raise ManifestError(f"{path}: {len(errors)} problem(s):\n  " + "\n  ".join(errors))
    return Manifest(expanded, path, manifest_hash(expanded), full_env)


def load(path: str, env: dict[str, str] | None = None) -> Manifest:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return parse(raw, path, env)
