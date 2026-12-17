"""W&B entry point for every run kind, plus result-JSON provenance."""

import json
import os
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from common.utils import run_info
from common.utils import atomic_io
from common.wandb_utils import run_logging as wandb_logging, naming as wandb_naming, registry as wandb_registry
from common.data.spec import shards_meta as sm
from common.data.spec.schema import DataSpec, spec_hash, spec_to_dict

# kind -> W&B project; existing project names are kept.
KIND_PROJECT = {
    "fanta": "fanta", "harvest": "fanta", "bpe": "bpe", "superbpe": "superbpe", "manta": "manta",
    "parity_bpe": "parity_bpe", "tokenizer_eval": "fanta", "data_prep": "pretraining", "pretrain": "pretraining",
    "eval": "pretraining", "lm_eval": "pretraining", "analysis": "analysis",
}
PROVENANCE_KEY = "_provenance"
RESULT_PROVENANCE_VERSION = 1


def run_name(kind: str, key: str, job_id: str | None = None) -> str:
    """Return `${kind}-${key}-slurm-${jobid}`, with a local timestamp outside SLURM."""
    suffix = f"slurm-{job_id}" if job_id else f"local-{run_info.utc_now().replace(':', '').replace('+0000', 'Z')}"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{kind}-{key}-{suffix}")


def spec_summary(spec: DataSpec | None, role: str | None = None) -> dict[str, Any] | None:
    if spec is None:
        return None
    out: dict[str, Any] = {"name": spec.name, "version": spec.version, "hash": spec_hash(spec)}
    if role:
        out["role"] = role
        out["parts"] = [
            {"role": owner, "part": p.name, "corpus": spec.corpora[p.corpus].source if p.corpus else None,  # type: ignore[index]
             "hf_split": p.split.hf_split, "range": [p.split.start, p.split.stop]}
            for owner, p in spec.resolved_parts(role)
        ]
    return out


def collect_provenance(kind: str, spec: DataSpec | None = None, spec_role: str | None = None,
                       lineage: Mapping[str, Any] | None = None, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Collect git, spec identity, data history, SLURM and hardware info for a run."""
    return {
        "kind": kind, "git": run_info.git_info(), "spec": spec_summary(spec, spec_role),
        "lineage": dict(lineage) if lineage else None, "slurm": run_info.slurm_info(),
        "hardware": run_info.hardware_info(), "host": run_info.runtime_info()["hostname"], "created_at": run_info.utc_now(),
        **(extra or {}),
    }


@dataclass
class Run:
    kind: str
    key: str
    name: str
    project: str
    config: dict[str, Any]
    provenance: dict[str, Any]
    wandb_run: Any = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    notes: str | None = None
    group: str | None = None

    @property
    def enabled(self) -> bool:
        return self.wandb_run is not None

    def wandb_info(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return {"run_id": getattr(self.wandb_run, "id", None), "url": getattr(self.wandb_run, "url", None), "project": self.project}

    def log(self, data: Mapping[str, Any], step: int | None = None) -> None:
        if self.enabled:
            self.wandb_run.log(dict(data), **({"step": step} if step is not None else {}))

    def update_config(self, values: Mapping[str, Any]) -> None:
        self.config.update(values)
        if self.enabled:
            self.wandb_run.config.update(dict(values), allow_val_change=True)

    def summary(self, values: Mapping[str, Any]) -> None:
        wandb_logging.set_summary(self, values)

    def set_final(self, metrics: Mapping[str, Any]) -> dict[str, Any]:
        return wandb_logging.set_final(self, metrics)

    def log_table(self, key: str, columns: list[str], rows: list[Any], step: int | None = None) -> None:
        wandb_logging.log_table(self, key, columns, rows, step)

    def alert(self, title: str, text: str) -> bool:
        return wandb_logging.alert(self, title, text)

    def finish(self) -> None:
        if self.enabled:
            self.wandb_run.finish()


def init_run(
    kind: str,
    config: Mapping[str, Any],
    *,
    key: str | None = None,
    spec: DataSpec | None = None,
    spec_role: str | None = None,
    lineage: Mapping[str, Any] | None = None,
    project: str | None = None,
    name: str | None = None,
    job_type: str | None = None,
    tags: list[str] | None = None,
    group: str | None = None,
    use_wandb: bool = True,
    resume_id_path: str | None = None,
    wandb_module: Any = None,
    notes: str | None = None,
    experiment: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
    tokenizer: Mapping[str, Any] | None = None,
    model: Mapping[str, Any] | None = None,
    train: Mapping[str, Any] | None = None,
    files: list[str] | None = None,
    run_id: str | None = None,
    naming_kind: str | None = None,
) -> Run:
    """Start or resume the W&B run of one job, never raising on W&B problems.

    Args:
        key: defaults to the spec name, then config["run_key"], then "run".
        name: falls back to $WANDB_NAME, a name derived from the config, then the legacy name.
        run_id: falls back to $WANDB_RUN_ID, then `resume_id_path`.
    """
    key = key or (spec.name if spec else None) or str(config.get("run_key") or "run")
    job_id = os.environ.get("SLURM_JOB_ID")
    name = name or os.environ.get("WANDB_NAME") or wandb_logging.derive_name(naming_kind or kind, key, config, spec.name if spec else None, job_id) \
        or run_name(kind, key, job_id)
    project = project or KIND_PROJECT.get(kind, kind)
    group = group or os.environ.get("WANDB_RUN_GROUP") or None
    prov = collect_provenance(kind, spec, spec_role, lineage)
    cfg = wandb_logging.namespaced_config({**config, "provenance": prov}, prov, experiment=experiment, data=data, tokenizer=tokenizer,
                                          model=model, train=train)
    if spec is not None:
        cfg["data_spec"] = spec_to_dict(spec, include_description=False)
    parsed = wandb_naming.parse_run_name(name) or {}
    sh = prov["spec"]["hash"] if prov["spec"] else None
    notes = notes or os.environ.get("WANDB_NOTES") or wandb_naming.make_notes(
        naming_kind or wandb_naming.TRACKING_KIND.get(kind, kind), factors=wandb_logging.factors_from_config(config) | wandb_logging.env_factors(),
        seed=config.get("seed") if isinstance(config.get("seed"), int) else None, spec=f"{prov['spec']['name']}@{sh[:6]}" if sh else None,
        role=os.environ.get("EXPERIMENT_ROLE"))
    tag_list = list(dict.fromkeys([*(tags or []), *[t for t in os.environ.get("EXPERIMENT_TAGS", "").split(";") if t]]))
    run = Run(kind, key, name, project, cfg, prov, tags=tag_list, notes=notes, group=group)
    if not use_wandb or os.environ.get("WANDB_MODE") == "disabled":
        return run
    try:
        wandb = wandb_module or __import__("wandb")
        run_id = run_id or os.environ.get("WANDB_RUN_ID") or None
        if not run_id and resume_id_path and os.path.exists(resume_id_path):
            with open(resume_id_path) as f:
                run_id = f.read().strip() or None
        nkind = naming_kind or wandb_naming.TRACKING_KIND.get(kind, kind)
        auto_tags = [kind] + wandb_naming.make_tags(
            nkind, parsed.get("stage") or os.environ.get("EXPERIMENT_STAGE"), factors=parsed.get("factors") or wandb_logging.factors_from_config(config),
            seed=parsed.get("seed", config.get("seed") if isinstance(config.get("seed"), int) else None), spec_hash=sh,
            git_commit=prov["git"]["commit"] or "unknown", exp=parsed.get("exp") or os.environ.get("EXPERIMENT_ID"),
            role=os.environ.get("EXPERIMENT_ROLE"), data_root=os.environ.get("B"))
        run.tags = list(dict.fromkeys([*tag_list, *auto_tags]))
        run.wandb_run = wandb.init(
            project=project, name=name, config=cfg, job_type=job_type or kind, group=group, tags=run.tags,
            id=run_id, resume="allow" if run_id else None, notes=notes, save_code=True,
        )
        if resume_id_path:
            os.makedirs(os.path.dirname(os.path.abspath(resume_id_path)), exist_ok=True)
            with open(resume_id_path, "w") as f:
                f.write(run.wandb_run.id)
        _announce(run, prov, files)
    except Exception as e:  # noqa: BLE001  observability must never take a training/prep job down
        warnings.warn(f"W&B init failed ({type(e).__name__}: {e}); continuing without it")
        run.wandb_run = None
    return run


def _announce(run: Run, prov: Mapping[str, Any], files: list[str] | None) -> None:
    """Set summary identity keys, attach config files and self-register a started run."""
    info = run.wandb_info() or {}
    parsed = wandb_naming.parse_run_name(run.name) or {}
    wandb_logging.set_summary(run, {"meta/name": run.name, "meta/kind": run.kind, "meta/exp": parsed.get("exp") or os.environ.get("EXPERIMENT_ID"),
                                    "meta/stage": parsed.get("stage") or os.environ.get("EXPERIMENT_STAGE"), "meta/seed": parsed.get("seed"),
                                    "meta/git": (prov["git"]["commit"] or "")[:8] or None, "meta/slurm_job": os.environ.get("SLURM_JOB_ID"),
                                    "meta/started": prov.get("created_at")})
    wandb_logging.attach_files(run, wandb_logging.config_files(extra=files or ()))
    reg = os.environ.get("EXPERIMENT_REGISTRY")
    if reg and info.get("run_id"):
        wandb_registry.register(os.environ.get("EXPERIMENT_ID") or run.group or "adhoc", os.environ.get("EXPERIMENT_JOB") or run.name, run.project,
                                str(info["run_id"]), run.name, run.group, info.get("url"), path=reg)


def log_artifact_refs(
    run: Run, *, tokenizer_checkpoint: str | None = None, vocab_json: str | None = None, shards_dir: str | None = None,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Record checkpoint, vocab and shard identities on the run as references, uploading nothing."""
    found: dict[str, Any] = {}
    if tokenizer_checkpoint:
        found["tokenizer_checkpoint"] = run_info.file_identity(tokenizer_checkpoint)
    if vocab_json:
        found["vocab_json"] = sm._vocab_identity(vocab_json)
    if shards_dir:
        meta_path = os.path.join(shards_dir, "shards_meta.json")
        found["shards"] = {"dir": shards_dir, **(sm.lineage_summary(sm.read_shards_meta(meta_path)) if os.path.exists(meta_path) else {"missing": True})}
    run.artifacts.update(found)
    run.provenance["artifacts"] = run.artifacts
    if run.enabled:
        wandb = wandb_module or __import__("wandb")
        for label, ident in found.items():
            path = ident.get("path") if label != "shards" else os.path.join(ident["dir"], "shards_meta.json")
            if not ident or ident.get("missing") or not path or not os.path.exists(path):
                continue
            art = wandb.Artifact(f"{label}-{(ident.get('sha256') or ident.get('spec_hash') or 'unhashed')[:12]}", type=label,
                                 metadata={k: v for k, v in ident.items() if k != "per_source"})
            art.add_reference("file://" + os.path.abspath(path), checksum=False)
            run.wandb_run.log_artifact(art)
    return found


def result_provenance(
    spec: DataSpec | None = None, spec_role: str | None = None, *, checkpoint: str | None = None, vocab_json: str | None = None,
    shards_meta: Mapping[str, Any] | None = None, run: Run | None = None, extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the provenance block of a result JSON (spec, eval data, git, checkpoint, vocab, run)."""
    return {
        "result_provenance_version": RESULT_PROVENANCE_VERSION, "created_at": run_info.utc_now(), "git": run_info.git_info(),
        "spec": spec_summary(spec, spec_role), "checkpoint": run_info.file_identity(checkpoint),
        "vocab_json": sm._vocab_identity(vocab_json), "lineage": sm.lineage_summary(shards_meta) if shards_meta else None,
        "wandb": run.wandb_info() if run else None, "slurm": run_info.slurm_info(), **(extra or {}),
    }


def write_result_json(path: str, payload: Mapping[str, Any], provenance: Mapping[str, Any] | None = None, run: Run | None = None) -> None:
    """Atomically write the record with "_provenance", a key that readers of top-level keys must skip."""
    if not isinstance(payload, Mapping):
        raise TypeError("result record must be a mapping (wrap lists under a key)")
    out = {**payload, PROVENANCE_KEY: dict(provenance) if provenance is not None else result_provenance(run=run)}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    atomic_io.write_json(path, out, indent=2, default=str)


def read_result_json(path: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return (record, provenance), with None provenance for legacy files."""
    with open(path) as f:
        data = json.load(f)
    prov = data.pop(PROVENANCE_KEY, None) if isinstance(data, dict) else None
    return data, prov
