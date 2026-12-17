"""Provenance checks, W&B run and result JSON for evals of pretrained models."""

import os
import warnings
from dataclasses import dataclass, field
from typing import Any

from common.wandb_utils import tracking
from common.wandb_utils import run_logging as wandb_logging
from common.data.languages import lang_codes
from common.data.spec import shards_meta as sm
from common.data.spec.schema import DataSpec, load_spec, spec_hash
from systems.pretraining import data_history


def train_shard_dir(checkpoint: str | None, explicit: str | None = None) -> str | None:
    """Return the model's training shard dir: explicit, else from the checkpoint sidecar, else None."""
    if explicit:
        return explicit
    side = data_history.read_sidecar(checkpoint) if checkpoint else None
    return ((side or {}).get("shards") or {}).get("dir") or ((side or {}).get("config") or {}).get("shard_dir")


def read_train_meta(directory: str | None) -> dict[str, Any] | None:
    if directory and os.path.exists(os.path.join(directory, "shards_meta.json")):
        return sm.read_shards_meta(directory)
    return None


def check_tokenizer_for_model(train_meta: dict[str, Any] | None, vocab_json: str | None, tokenizer_checkpoint: str | None,
                              strict: Any = "auto") -> list[str]:
    """Check the eval tokenizer against the model's shards, raising on a v2 hash mismatch and returning notes."""
    if train_meta is None:
        return ["model's training shards_meta not available: tokenizer/vocab not verified against the training data"]
    mode = data_history.resolve_mode(strict, train_meta)
    try:
        return sm.check_shards_vs_tokenizer(train_meta, vocab_json=vocab_json, checkpoint=tokenizer_checkpoint, strict=mode == "strict")
    except sm.TokenizerMismatchError as e:
        if mode != "warn":
            raise
        warnings.warn(f"tokenizer/vocab mismatch downgraded to a warning (legacy v1 meta or lineage_strict=false): {e}", stacklevel=2)
        return [f"mismatch downgraded to a warning: {e}"]


def language_report(keys: list[str], source_hint: str | None = None) -> dict[str, Any]:
    """Report status and canonical key of a result's language keys, without dropping any."""
    norm = lang_codes.Normalizer(source_hint)
    res = {k: norm.resolve(k) for k in keys}
    return {"n": len(keys), "status": {s: sum(r.status == s for r in res.values()) for s in {r.status for r in res.values()}},
            "mapped": {k: r.canonical for k, r in res.items() if r.canonical and r.canonical != k},
            "no_canonical_key": sorted(k for k, r in res.items() if not r.canonical)}


def flatten_numeric(payload: Any, prefix: str = "") -> dict[str, float]:
    """Flatten numeric leaves into '/'-joined keys, skipping keys that start with '_'."""
    out: dict[str, float] = {}
    if isinstance(payload, dict):
        for k, v in payload.items():
            if not str(k).startswith("_"):
                out.update(flatten_numeric(v, f"{prefix}{k}/"))
    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        out[prefix.rstrip("/")] = float(payload)
    return out


@dataclass
class EvalRun:
    kind: str
    checkpoint: str | None
    vocab_json: str | None
    meta: dict[str, Any] | None
    spec: DataSpec | None
    spec_role: str | None
    run: tracking.Run
    extra: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    _prov: dict[str, Any] | None = None

    def provenance(self, language_keys: list[str] | None = None) -> dict[str, Any]:
        """Build the result `_provenance`, with a language report if language_keys is given."""
        if self._prov is None:
            self._prov = tracking.result_provenance(
                self.spec, self.spec_role if self.spec else None, checkpoint=self.checkpoint if self.checkpoint and os.path.isfile(self.checkpoint) else None,
                vocab_json=self.vocab_json, shards_meta=self.meta, run=self.run, extra={**self.extra, "lineage_notes": self.notes},
            )
        return {**self._prov, **({"language_keys": language_report(language_keys)} if language_keys else {})}

    def write(self, payload: dict[str, Any], path: str, language_keys: list[str] | None = None) -> None:
        """Atomically write the record and `_provenance` to path."""
        tracking.write_result_json(path, payload, provenance=self.provenance(language_keys))

    def finish(self, payload: dict[str, Any], json_out: str | None = None, metrics: dict[str, float] | None = None) -> dict[str, Any]:
        """Write the record if json_out is given, log metrics to W&B, close the run and return the provenance."""
        if json_out:
            self.write(payload, json_out)
        flat = metrics if metrics is not None else flatten_numeric(payload)
        self.run.log(flat)
        wandb_logging.log_eval_final(self.run, payload, flat)
        self.run.finish()
        return self.provenance()


def begin_eval(kind: str, key: str, *, checkpoint: str | None, vocab_json: str | None = None, shard_dir: str | None = None,
               tokenizer_checkpoint: str | None = None, spec_path: str | None = None, spec_role: str = "heldout",
               strict: Any = "auto", config: dict[str, Any] | None = None, use_wandb: bool = True, project: str | None = None,
               run_name: str | None = None, job_type: str | None = None, model_vocab_size: int | None = None, train_dir: str | None = None,
               eval_data: dict[str, Any] | None = None, language_keys: list[str] | None = None) -> EvalRun:
    """Verify eval shards, model and tokenizer against each other, then start the W&B run."""
    meta: dict[str, Any] | None = None
    notes: list[str] = []
    train_meta = read_train_meta(train_shard_dir(checkpoint, train_dir))
    if vocab_json and shard_dir and not os.path.exists(vocab_json) and data_history.resolve_mode(strict, sm.read_shards_meta(shard_dir)) == "warn":
        notes.append(f"vocab_json {vocab_json!r} not on disk (legacy shards): vocab identity not verified")
        vocab_json = None
    if shard_dir:
        meta, found = data_history.verify_shards(shard_dir, vocab_json or "", strict)
        notes += found + data_history.check_model_vs_shards(meta, model_vocab_size, train_meta)
    if tokenizer_checkpoint or (vocab_json and not shard_dir):
        notes += check_tokenizer_for_model(train_meta, vocab_json, tokenizer_checkpoint, strict)
    spec = load_spec(spec_path) if spec_path else None
    if spec is not None:
        if spec_role not in spec.roles:
            raise ValueError(f"spec {spec.name!r} has no role {spec_role!r} (roles: {sorted(spec.roles)})")
        recorded = ((meta or {}).get("spec") or {}).get("hash")
        if meta is not None and recorded and recorded != spec_hash(spec):
            raise sm.TokenizerMismatchError(f"eval shards were built from spec hash {recorded[:12]}, --spec has {spec_hash(spec)[:12]}")
        if meta is not None and not recorded:
            notes.append("eval shards carry no spec hash (legacy prep): spec/role recorded from --spec, not verified")
    extra: dict[str, Any] = {"eval_data": {"role": spec_role if spec else None, "shard_dir": shard_dir, **(eval_data or {})}}
    side = data_history.read_sidecar(checkpoint) if checkpoint else None
    extra["model_lineage"] = {k: side.get(k) for k in ("shards", "spec_hash", "git", "step", "vocab_json")} if side else None
    if meta is not None and (meta.get("lang_token_ranges") or meta.get("lang_counts")):
        extra["language_keys"] = language_report(list(meta.get("lang_token_ranges") or meta["lang_counts"]))
    elif language_keys:
        extra["language_keys"] = language_report(language_keys)
    for note in notes:
        print(f"[lineage] {note}")
    run = tracking.init_run(kind, {**(config or {}), "checkpoint": checkpoint, "eval_shard_dir": shard_dir}, key=key, spec=spec,
                            spec_role=spec_role if spec else None, lineage=sm.lineage_summary(meta) if meta else None,
                            project=project, name=run_name or None, job_type=job_type, use_wandb=use_wandb)
    return EvalRun(kind, checkpoint, vocab_json, meta, spec, spec_role, run, extra, notes)


def add_eval_args(parser: Any, default_role: str = "heldout") -> None:
    """Add the optional provenance flags shared by the eval CLIs."""
    parser.add_argument("--spec", default=None, help="DataSpec YAML to record and check against the eval shards")
    parser.add_argument("--spec-role", default=default_role, help="role of --spec the eval shards were built from")
    parser.add_argument("--strict-lineage", default="auto", choices=["auto", "true", "false"], help="whether a tokenizer/vocab mismatch with the training shards is an error")
    parser.add_argument("--no-wandb", action="store_true", help="skip the W&B run")
    parser.add_argument("--wandb-project", default="pretraining")
    parser.add_argument("--run-name", default="")
    wandb_logging.add_wandb_args(parser, force=True)


def begin_from_args(args: Any, kind: str, key: str, **kw: Any) -> EvalRun:
    """Call begin_eval with the add_eval_args flags of `args`, tolerating missing attributes."""
    role = kw.pop("spec_role", "heldout")
    wandb_logging.apply_wandb_args(args)
    return begin_eval(
        kind, key, spec_path=getattr(args, "spec", None), spec_role=getattr(args, "spec_role", None) or role,
        strict=getattr(args, "strict_lineage", "auto"), use_wandb=not getattr(args, "no_wandb", True),
        project=getattr(args, "wandb_project", None), run_name=getattr(args, "run_name", ""), **kw,
    )
