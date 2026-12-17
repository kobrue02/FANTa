"""Training-side data history: shards_meta checks, W&B run start and checkpoint provenance sidecars."""

import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

from common.utils import run_info
from common.utils import atomic_io
from common.wandb_utils import tracking
from common.data.spec import shards_meta as sm
from common.data.spec.schema import DataSpec, load_spec, spec_hash

SIDECAR_SUFFIX = ".provenance.json"
SIDECAR_VERSION = 1


def sidecar_path(checkpoint_path: str) -> str:
    return checkpoint_path + SIDECAR_SUFFIX


def read_sidecar(checkpoint_path: str) -> dict[str, Any] | None:
    """Return a checkpoint's provenance sidecar, or None for a legacy checkpoint without one."""
    path = sidecar_path(checkpoint_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def remove_sidecar(checkpoint_path: str) -> None:
    """Delete the sidecar of a removed checkpoint, if any."""
    try:
        os.remove(sidecar_path(checkpoint_path))
    except FileNotFoundError:
        pass


def resolve_mode(flag: Any, meta: dict[str, Any]) -> str:
    """Map the lineage_strict flag to "strict", "errors" or "warn" (auto depends on the meta version)."""
    if isinstance(flag, bool):
        return "strict" if flag else "warn"
    text = str(flag or "auto").strip().lower()
    if text in ("true", "1", "yes", "strict"):
        return "strict"
    if text in ("false", "0", "no", "warn"):
        return "warn"
    if text != "auto":
        raise ValueError(f"lineage_strict must be auto/true/false, got {flag!r}")
    return "errors" if int(meta.get("schema_version") or 1) >= 2 else "warn"


def verify_shards(shard_dir: str, vocab_json: str = "", strict: Any = "auto") -> tuple[dict[str, Any], list[str]]:
    """Check shard_dir's shards_meta against the vocab and tokenizer, returning (meta, warnings)."""
    meta = sm.read_shards_meta(shard_dir)
    mode = resolve_mode(strict, meta)
    v2 = int(meta.get("schema_version") or 1) >= 2
    recorded = meta.get("checkpoint")
    ckpt = recorded if (v2 and recorded and os.path.exists(recorded)) else None
    found: list[str] = []
    try:
        found = list(sm.check_shards_vs_tokenizer(meta, vocab_json=vocab_json or None, checkpoint=ckpt, strict=False))
    except sm.TokenizerMismatchError as e:
        if mode != "warn":
            raise
        found = [str(e)]
    if v2 and recorded and ckpt is None:
        found.append(f"tokenizer checkpoint {recorded!r} named by shards_meta is not on disk: sha256 not re-verified")
    hard = [w for w in found if not w.startswith("vocab JSON has")]  # The entry-count hint is a heuristic, never fatal.
    if mode == "strict" and hard:
        raise sm.TokenizerMismatchError(f"{shard_dir}: strict lineage check failed:\n  " + "\n  ".join(hard))
    for w in found:
        warnings.warn(f"{shard_dir}: {w}", stacklevel=2)
    return meta, found


def check_model_vs_shards(meta: dict[str, Any], model_vocab_size: int | None, train_meta: dict[str, Any] | None,
                          what: str = "held-out shards") -> list[str]:
    """Check that the model's vocab size and tokenizer/vocab hashes match `meta`, returning warnings."""
    errors: list[str] = []
    notes: list[str] = []
    if model_vocab_size is not None and meta.get("vocab_size") and int(meta["vocab_size"]) != int(model_vocab_size):
        errors.append(f"{what} vocab_size {meta['vocab_size']} != model vocab_size {model_vocab_size}")
    if train_meta is None:
        notes.append("model's training shards_meta not available: tokenizer identity vs the model's training data unverified")
    else:
        for label in ("checkpoint", "vocab_json"):
            a = ((meta.get("tokenizer") or {}).get(label) or {}).get("sha256")
            b = ((train_meta.get("tokenizer") or {}).get(label) or {}).get("sha256")
            if a and b and a != b:
                errors.append(f"tokenizer {label} sha256 differs: {what} {a[:12]} vs training shards {b[:12]}")
            elif not (a and b):
                notes.append(f"tokenizer {label} identity missing in one meta (legacy v1): not compared")
    if errors:
        raise sm.TokenizerMismatchError("model vs " + what + " mismatch:\n  " + "\n  ".join(errors))
    return notes


@dataclass
class Provenance:
    kind: str
    shard_dir: str
    vocab_json: str
    meta: dict[str, Any]
    strict: bool
    warnings: list[str]
    config: dict[str, Any]
    spec: DataSpec | None = None
    run: tracking.Run | None = None
    _static: dict[str, Any] = field(default_factory=dict)

    def start_wandb(self, cfg: Any, run_config: dict[str, Any], output_dir: str | None = None, job_type: str = "train",
                    resume: bool = True) -> Any:
        """Start or resume the W&B run with the shards history in its config, returning None if W&B is off or fails."""
        out = output_dir or getattr(cfg, "output_dir", "")
        role = ((self.meta.get("spec") or {}).get("role"))
        family = (self.meta.get("tokenizer") or {}).get("system")
        run = tracking.init_run(
            self.kind, {**run_config, **({"tokenizer_family": family} if family else {})}, key=getattr(cfg, "run_name", "") or os.path.basename(os.path.normpath(out or "run")),
            spec=self.spec, spec_role=role if self.spec and role in self.spec.roles else None,
            lineage=sm.lineage_summary(self.meta), project=getattr(cfg, "wandb_project", None), name=getattr(cfg, "run_name", "") or None,
            job_type=job_type, resume_id_path=os.path.join(out, "wandb_run_id.txt") if (out and resume) else None,
            naming_kind=_naming_kind(self.kind, job_type, type(cfg).__name__), tokenizer=self._tokenizer_block(),
            train={k: getattr(cfg, k) for k in ("learning_rate", "total_steps", "per_device_batch_size", "grad_accum_steps", "seq_len", "seed",
                                                 "warmup_ratio", "lr_scheduler_type", "dtype", "sharding") if hasattr(cfg, k)},
            model={k: run_config[k] for k in ("model_size", "model_params", "vocab_size", "world_size", "effective_batch_size", "planned_training_tokens",
                                               "tokens_per_param") if k in run_config},
        )
        try:
            tracking.log_artifact_refs(run, vocab_json=self.vocab_json or None, shards_dir=self.shard_dir)
        except Exception as e:  # noqa: BLE001  identities are best-effort, never stop a training job
            warnings.warn(f"artifact identities not logged: {e}")
        self.run = run
        return run.wandb_run

    def _tokenizer_block(self) -> dict[str, Any]:
        """Build the `tokenizer` config namespace from the shards' recorded identity."""
        tok = self.meta.get("tokenizer") or {}
        vocab = self._static.get("vocab_json") or {}
        return {k: v for k, v in {"family": tok.get("system"), "vocab_json": vocab.get("path"), "vocab_sha256": vocab.get("sha256"),
                                  "checkpoint": self._static.get("tokenizer_checkpoint"), "vocab_size": tok.get("vocab_size")}.items() if v}

    def payload(self, checkpoint_path: str, step: int) -> dict[str, Any]:
        tok = self.meta.get("tokenizer") or {"checkpoint": self._static.get("tokenizer_checkpoint")}
        return {
            "sidecar_version": SIDECAR_VERSION, "kind": self.kind, "checkpoint": os.path.basename(checkpoint_path), "step": step,
            "saved_at": run_info.utc_now(), "git": self._static["git"], "config": self.config,
            "spec_hash": (self.meta.get("spec") or {}).get("hash") or (spec_hash(self.spec) if self.spec else None),
            "shards": {"dir": self.shard_dir, **sm.lineage_summary(self.meta)}, "tokenizer": tok,
            "vocab_json": self._static.get("vocab_json"), "lineage_warnings": self.warnings,
            "wandb": self.run.wandb_info() if self.run else None, "slurm": run_info.slurm_info(),
        }

    def write(self, checkpoint_path: str, step: int) -> str:
        """Atomically write the checkpoint's provenance sidecar (main rank, after every save)."""
        path = sidecar_path(checkpoint_path)
        atomic_io.write_json(path, self.payload(checkpoint_path, step), indent=2, default=str)
        return path


def _naming_kind(kind: str, job_type: str, cfg_class: str) -> str | None:
    """Return the wandb_naming kind of a training run (dec or oovdec)."""
    if kind != "pretrain":
        return None
    return "oovdec" if "Oov" in cfg_class else "dec"


def begin(kind: str, cfg: Any, vocab_json: str | None = None) -> Provenance:
    """Verify cfg.shard_dir against the vocab and return the Provenance, before any model or data is built."""
    import dataclasses

    vocab = getattr(cfg, "vocab_json", "") if vocab_json is None else vocab_json
    vocab = vocab or ""
    meta, found = verify_shards(cfg.shard_dir, vocab, getattr(cfg, "lineage_strict", "auto"))
    spec = load_spec(cfg.data_spec) if getattr(cfg, "data_spec", "") else None
    recorded = (meta.get("spec") or {}).get("hash")
    if spec is not None and recorded and spec_hash(spec) != recorded:
        raise sm.TokenizerMismatchError(f"data_spec {cfg.data_spec} hash {spec_hash(spec)[:12]} != shards spec hash {recorded[:12]}")
    tok_ckpt = (meta.get("tokenizer") or {}).get("checkpoint") or {}
    static = {
        "git": run_info.git_info(), "vocab_json": run_info.file_identity(vocab) if vocab else None,
        "tokenizer_checkpoint": tok_ckpt.get("path") or meta.get("checkpoint"),
    }
    return Provenance(kind, cfg.shard_dir, vocab, meta, resolve_mode(getattr(cfg, "lineage_strict", "auto"), meta) == "strict", found,
                      dataclasses.asdict(cfg), spec=spec, _static=static)
