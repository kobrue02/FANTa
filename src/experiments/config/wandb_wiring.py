"""W&B run names, ids, environment and registration for the driver's jobs."""

import os
import re
from dataclasses import dataclass, field
from typing import Any

from common.wandb_utils import tracking, naming as N, registry as wandb_registry
from experiments.config.manifest import Manifest

NAMING_TO_TRACKING = {  # naming kind -> tracking.init_run kind
    "seg": "fanta", "bpe": "bpe", "harvest": "harvest", "tokeval": "tokenizer_eval", "oovshare": "tokenizer_eval", "dec": "pretrain", "oovdec": "pretrain",
    "bpb": "eval", "lmeval": "lm_eval", "sib": "lm_eval",
}
CELL = re.compile(r"^m(?P<lm>[0-9.]+)_(?:a(?P<af>[0-9.]+)|(?P<cur>curr))(?:_(?P<kind>mm|ab)(?P<mm>[a-z0-9]+))?$")
MORPH_MODE_FACTOR = "ab"  # the W&B module has no `mm` factor code, so comparison cells use the ablation slot


@dataclass(frozen=True)
class RunSpec:
    """One wandb run of a job."""

    cmd_index: int
    label: str
    kind: str
    name: str
    run_id: str
    project: str
    factors: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None


def project_of(m: Manifest, naming_kind: str) -> str:
    logical = tracking.KIND_PROJECT[NAMING_TO_TRACKING[naming_kind]]
    return m["wandb"]["projects"].get(logical, logical)


def make_spec(m: Manifest, job_name: str, label: str, stage: str, kind: str, factors: dict[str, Any], seed: int | None, cmd_index: int = 0) -> RunSpec:
    """Builds the RunSpec of one job command."""
    name = N.make_run_name(m.id, stage.split("_")[0], kind, factors, seed)
    return RunSpec(cmd_index, label, kind, name, N.make_run_id(m.id, f"{job_name}.{label}"), project_of(m, kind), dict(factors), seed)


def with_run_id(argv: list[str], spec: RunSpec) -> list[str]:
    return [*argv, "--run-id", spec.run_id]


def cell_factors(m: Manifest, cell: str) -> dict[str, Any]:
    """Returns the name factors of a grid cell id, or {} for other ids."""
    mt = CELL.match(cell)
    if not mt:
        return {}
    out: dict[str, Any] = {"lm": float(mt["lm"]) if "." in mt["lm"] else int(mt["lm"])}
    if mt["cur"]:
        sched = m["grid"]["curriculum"]["schedule"]
        out["cur"] = f"{sched[0]['anchor_fraction']:g}to{sched[-1]['anchor_fraction']:g}"
    else:
        out["af"] = float(mt["af"])
    if mt["mm"]:
        out[MORPH_MODE_FACTOR] = f"{mt['kind']}{mt['mm']}"
    return out


def tokenizer_factors(m: Manifest, t: str) -> dict[str, Any]:
    """Returns the tokenizer identity as run-name factors."""
    if t == "bpe":
        return {"tk": "bpe", "vs": f"{int(m['finalists']['harvest_vocab_size']) // 1000}k"}
    cf = cell_factors(m, t)
    return {"tk": "fanta", **cf} if cf else {"tk": "fanta", "sp": t}


def role_and_control(m: Manifest, t: str) -> tuple[str, str]:
    """Returns (role, control) of a tokenizer candidate."""
    if t == "bpe":
        return "reference", ""
    ref = m["gates"]["G0a"].get("reference")
    mt = CELL.match(t)
    if mt and mt["mm"]:  # a comparison cell's control is the base cell without the suffix
        base = t.rsplit(f"_{mt['kind']}", 1)[0]
        return "treatment", N.describe_factors(cell_factors(m, base)) + (", morph_mode=pseudo" if mt["kind"] == "mm" else ", all loss terms on")
    if t == ref:
        return "control", ""
    return "treatment", N.describe_factors(cell_factors(m, ref)) if ref else ""


def registry_file(m: Manifest) -> str:
    return os.path.abspath(os.path.join(m.path_of("state_root"), "wandb_runs.jsonl"))


def _safe(text: str) -> str:
    return N.env_safe(text)


def job_wandb_env(m: Manifest, job: Any, spec_hash: str) -> dict[str, str]:
    """Returns the comma-free W&B and experiment environment of one job."""
    env: dict[str, str] = {"WANDB_RUN_GROUP": job.group or N.group_for(m.id), "EXPERIMENT_REGISTRY": registry_file(m), "EXPERIMENT_LOG_DIR": os.path.abspath(m.path_of("logs_root")),
                           "EXPERIMENT_FILES": ";".join(os.path.abspath(p) for p in [*job.files, os.path.abspath(m.path)] if p)}
    first = job.runs[0] if job.runs else None
    if job.factors:
        env["EXPERIMENT_FACTORS"] = ";".join(f"{k}={N.fmt_value(v)}" for k, v in job.factors.items())
    if job.role:
        env["EXPERIMENT_ROLE"] = job.role
    if job.control:
        env["EXPERIMENT_CONTROL_OF"] = _safe(job.control)
    if job.question:
        env["EXPERIMENT_QUESTION"] = _safe(job.question)
    if job.eval_variant:
        env["EXPERIMENT_EVAL_VARIANT"] = job.eval_variant
    if first:
        spec = f"{m.raw['data']['spec'].rsplit('/', 1)[-1].removesuffix('.yml')}@{spec_hash[:6]}"
        env["WANDB_NAME"] = first.name
        env["WANDB_NOTES"] = _safe(N.make_notes(first.kind, factors=first.factors, seed=first.seed, spec=spec, control=job.control or None, role=job.role or None,
                                                  extra=job.question or None))
        env["EXPERIMENT_TAGS"] = ";".join(N.make_tags(first.kind, job.stage.split("_")[0], factors=first.factors, seed=first.seed, spec_hash=spec_hash, role=job.role or None,
                                                       exp=m.id))
        if job.wrapper and len(job.runs) == 1:
            env["WANDB_RUN_ID"] = first.run_id
    else:
        env["WANDB_NOTES"] = _safe(f"experiment {m.id} manifest {m.hash[:12]} job {job.name}")
    return env


def register_job(m: Manifest, job: Any) -> list[str]:
    """Records the job's run ids before it starts; idempotent across retries."""
    path = registry_file(m)
    have = {(r.get("project"), r.get("run_id")): r for r in wandb_registry.read_registry(path)}
    done = []
    for spec in job.runs:
        old = have.get((spec.project, spec.run_id))
        if old and old.get("name") == spec.name:
            continue
        group = job.group or N.group_for(m.id)
        url = f"https://wandb.ai/{m['wandb']['entity']}/{spec.project}/runs/{spec.run_id}"
        wandb_registry.register(m.id, job.name, spec.project, spec.run_id, spec.name, group, url, path=path, entity=m["wandb"]["entity"])
        done.append(spec.run_id)
    return done


def question_for(role: str, factors: dict[str, Any], control: str) -> str:
    """Returns one sentence on what the run tests and against which control."""
    what = N.describe_factors(factors) or "the configuration"
    if role == "treatment":
        return f"Effect of {what} versus the control ({control})"
    if role == "control":
        return f"Control run ({what}) that the treatment cells are compared against"
    if role == "reference":
        return "BPE reference trained on the same data spec"
    return f"Run of {what}"


def seed_of(run: str) -> int | None:
    mt = re.search(r"_s(\d+)$", run)
    return int(mt.group(1)) if mt else None
