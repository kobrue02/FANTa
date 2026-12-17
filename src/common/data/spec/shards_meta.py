"""shards_meta.json v2: the v1 keys plus provenance, with reading, checking and merging."""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from common.utils import run_info
from common.utils import atomic_io
from common.data.spec.schema import DataSpec, spec_hash, spec_to_dict

SCHEMA_VERSION = 2
_SUMMED = ("docs", "tokens", "bytes", "truncated_docs", "dropped_duplicate_docs", "dropped_quota_docs")
V2_SECTIONS = ("spec", "code", "tokenizer", "invocation", "per_language", "per_source", "processing", "runtime", "wandb")


class TokenizerMismatchError(ValueError):
    """Shards were produced with a different tokenizer than the one supplied."""


@dataclass
class PrepContext:
    """Optional inputs of the writer beyond data_prep's v1 dict."""

    argv: Sequence[str] | None = None
    args: Mapping[str, Any] | None = None
    spec: DataSpec | None = None
    spec_role: str | None = None
    vocab_json_path: str | None = None
    tokenizer_config: Mapping[str, Any] | None = None
    seed: int | None = None
    wandb: Mapping[str, Any] | None = None  # {"run_id", "url", "project"}
    started_at: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


def _vocab_identity(path: str | None) -> dict[str, Any] | None:
    ident = run_info.file_identity(path)
    if ident and not ident.get("missing"):
        try:
            with open(path, encoding="utf-8") as f:  # type: ignore[arg-type]
                data = json.load(f)
            ident["num_entries"] = len(data["vocab"] if isinstance(data, dict) and "vocab" in data else data)
        except (OSError, ValueError, TypeError):
            ident["num_entries"] = None
    return ident


def _per_language(meta: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    source = meta.get("dataset")
    skip = meta.get("skip_docs_per_language") or {}
    dups = meta.get("dropped_duplicates_by_lang") or {}
    quota = meta.get("dropped_quota_by_lang") or {}
    trunc = meta.get("num_truncated_by_lang") or {}
    accepted = meta.get("bytes_accepted_by_lang") or {}
    out = {}
    for lang, c in meta.get("lang_counts", {}).items():
        start = int(skip.get(lang, 0))
        dup = int((dups.get(lang) or {}).get("docs", 0))
        q = int(quota.get(lang, 0))
        out[lang] = {
            "docs": c["docs"], "tokens": c["tokens"], "bytes": c["bytes"], "bytes_accepted": accepted.get(lang),
            "truncated_docs": trunc.get(lang, 0), "dropped_duplicate_docs": dup, "dropped_quota_docs": q,
            "by_source": {source: {"docs": c["docs"], "tokens": c["tokens"], "bytes": c["bytes"]}},
            # `end` is the accounted stream position (skipped, accepted and dropped docs); a prefetching reader may have
            # read further.
            "ranges": [{"source": source, "start": start, "end": start + c["docs"] + dup + q}],
        }
    return out


def _per_source(per_language: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Sum the per-language by_source breakdowns into totals per source."""
    out: dict[str, dict[str, int]] = {}
    for info in per_language.values():
        for source, c in info["by_source"].items():
            s = out.setdefault(source, {"docs": 0, "tokens": 0, "bytes": 0, "languages": 0})
            s["languages"] += 1
            for k in ("docs", "tokens", "bytes"):
                s[k] += c[k]
    return out


def build_shards_meta_v2(meta_v1: Mapping[str, Any], ctx: PrepContext | None = None) -> dict[str, Any]:
    """Return data_prep's v1 dict with the v2 sections added."""
    ctx = ctx or PrepContext()
    meta = dict(meta_v1)
    per_language = _per_language(meta)
    spec = ctx.spec
    meta.update({
        "schema_version": SCHEMA_VERSION,
        "spec": None if spec is None else {
            "name": spec.name, "version": spec.version, "hash": spec_hash(spec), "role": ctx.spec_role,
            "snapshot": spec_to_dict(spec),
        },
        "code": run_info.git_info(),
        "tokenizer": {
            "system": meta.get("system"), "checkpoint": run_info.file_identity(meta.get("checkpoint")),
            "vocab_json": _vocab_identity(ctx.vocab_json_path), "vocab_size": meta.get("vocab_size"),
            "eos_id": meta.get("eos_id"), "hash_buckets": meta.get("hash_buckets"), "oov_bytes_cap": meta.get("oov_bytes_cap"),
            "config": dict(ctx.tokenizer_config) if ctx.tokenizer_config else None,
        },
        "invocation": {"argv": list(ctx.argv) if ctx.argv is not None else None, "args": dict(ctx.args) if ctx.args else None,
                       "seed": ctx.seed},
        "per_language": per_language,
        "per_source": _per_source(per_language),
        "processing": {
            "max_doc_bytes": meta.get("max_doc_bytes"), "num_truncated_docs": meta.get("num_truncated_docs"),
            "dedup": {"enabled": meta.get("dedup_enabled"), "dropped_docs": meta.get("dropped_duplicate_docs"),
                      "dropped_bytes": meta.get("dropped_duplicate_bytes")},
            "quota": {"tokens_per_language": meta.get("tokens_per_language"), "bytes_per_language": meta.get("bytes_per_language"),
                      "docs_per_language": meta.get("docs_per_language"), "dropped_docs": meta.get("dropped_quota_docs")},
        },
        "runtime": {**run_info.runtime_info(), "slurm": run_info.slurm_info(), "hardware": run_info.hardware_info(),
                    "started_at": ctx.started_at, "finished_at": run_info.utc_now()},
        "wandb": dict(ctx.wandb) if ctx.wandb else None,
    })
    if ctx.extra:
        meta["extra"] = dict(ctx.extra)
    return meta


def write_shards_meta(output_dir: str, meta_v1: Mapping[str, Any], ctx: PrepContext | None = None) -> dict[str, Any]:
    """Atomically write <output_dir>/shards_meta.json as v2 and return it."""
    meta = build_shards_meta_v2(meta_v1, ctx)
    path = os.path.join(output_dir, "shards_meta.json")
    atomic_io.write_json(path, meta, indent=2)
    return meta


def read_shards_meta(path: str) -> dict[str, Any]:
    """Load a shards_meta.json or its directory, filling v2 sections of a v1 file with None."""
    if os.path.isdir(path):
        path = os.path.join(path, "shards_meta.json")
    with open(path) as f:
        meta = json.load(f)
    meta.setdefault("schema_version", 1)
    for section in V2_SECTIONS:
        meta.setdefault(section, None)
    return meta


def check_shards_vs_tokenizer(
    meta: Mapping[str, Any], vocab_json: str | None = None, checkpoint: str | None = None, strict: bool = False,
) -> list[str]:
    """Raise TokenizerMismatchError on every disagreement between shards and tokenizer, returning unverified items as warnings.

    Args:
        strict: turn warnings into errors.
    """
    tok = meta.get("tokenizer") or {}
    errors: list[str] = []
    warnings: list[str] = []
    for label, supplied, recorded in (
        ("checkpoint", checkpoint, tok.get("checkpoint")),
        ("vocab_json", vocab_json, tok.get("vocab_json")),
    ):
        if supplied is None:
            continue
        if not os.path.exists(supplied):
            errors.append(f"{label} {supplied!r} does not exist")
            continue
        if recorded and recorded.get("sha256"):
            actual = run_info.file_sha256(supplied)
            if actual != recorded["sha256"]:
                errors.append(f"{label} sha256 differs: shards were prepped with {recorded.get('path')!r} "
                              f"({recorded['sha256'][:12]}), supplied {supplied!r} ({actual[:12]})")
        elif label == "checkpoint" and meta.get("checkpoint"):
            if os.path.basename(meta["checkpoint"]) != os.path.basename(supplied):
                errors.append(f"checkpoint name differs: shards {meta['checkpoint']!r}, supplied {supplied!r}")
            warnings.append("checkpoint content not verifiable (v1 shards_meta has no sha256); only the file name was compared")
        else:
            warnings.append(f"{label} not verifiable: shards_meta records no {label} identity (v{meta.get('schema_version', 1)})")
    n_vocab = (tok.get("vocab_json") or {}).get("num_entries")
    if vocab_json and n_vocab is None and meta.get("vocab_size") and os.path.exists(vocab_json):
        n = _vocab_identity(vocab_json)
        n_vocab = n.get("num_entries") if n else None  # type: ignore[union-attr]
        if n_vocab is not None and n_vocab + 1 != meta["vocab_size"] and n_vocab != meta["vocab_size"]:
            warnings.append(f"vocab JSON has {n_vocab} entries, shards vocab_size is {meta['vocab_size']} (hash/eos ids not counted?)")
    if errors or (strict and warnings):
        raise TokenizerMismatchError("shards vs tokenizer mismatch:\n  " + "\n  ".join(errors + (warnings if strict else [])))
    return warnings


def merge_shards_meta_v2(metas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum the v2 metadata of parallel jobs that share tokenizer, spec hash and vocab size."""
    if not metas:
        raise ValueError("no shards_meta to merge")
    first = metas[0]
    for m in metas[1:]:
        for key, get in (("tokenizer checkpoint", lambda x: ((x.get("tokenizer") or {}).get("checkpoint") or {}).get("sha256")),
                         ("tokenizer vocab_json", lambda x: ((x.get("tokenizer") or {}).get("vocab_json") or {}).get("sha256")),
                         ("spec hash", lambda x: (x.get("spec") or {}).get("hash")), ("vocab_size", lambda x: x.get("vocab_size"))):
            if get(m) != get(first):
                raise TokenizerMismatchError(f"cannot merge shards_meta: {key} differs between jobs ({get(first)!r} vs {get(m)!r})")
    out = dict(first)
    per_language: dict[str, dict[str, Any]] = {}
    for m in metas:
        for lang, info in (m.get("per_language") or _per_language(m)).items():
            cur = per_language.setdefault(lang, {k: 0 for k in _SUMMED} | {"ranges": [], "by_source": {}})
            for k in _SUMMED:
                cur[k] += info.get(k, 0) or 0
            cur["ranges"].extend(info["ranges"])
            for source, c in info["by_source"].items():
                tot = cur["by_source"].setdefault(source, {"docs": 0, "tokens": 0, "bytes": 0})
                for k in tot:
                    tot[k] += c[k]
    out["schema_version"] = SCHEMA_VERSION
    out["per_language"] = per_language
    out["per_source"] = _per_source(per_language)
    out["lang_counts"] = {lang: {k: v[k] for k in ("docs", "tokens", "bytes")} for lang, v in per_language.items()}
    out["num_docs"] = sum(v["docs"] for v in per_language.values())
    out["total_tokens"] = sum(v["tokens"] for v in per_language.values())
    out["merged_from"] = [(m.get("runtime") or {}).get("slurm", {}).get("job_id") or m.get("dataset") for m in metas]
    return out


def lineage_summary(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Return the data fields a W&B run or result JSON should carry."""
    tok = meta.get("tokenizer") or {}
    spec = meta.get("spec") or {}
    return {
        "schema_version": meta.get("schema_version", 1), "spec_name": spec.get("name"), "spec_hash": spec.get("hash"),
        "spec_role": spec.get("role"), "git_commit": (meta.get("code") or {}).get("commit"),
        "tokenizer_checkpoint_sha256": ((tok.get("checkpoint") or {}).get("sha256")),
        "vocab_json_sha256": ((tok.get("vocab_json") or {}).get("sha256")), "vocab_size": meta.get("vocab_size"),
        "total_tokens": meta.get("total_tokens"), "num_docs": meta.get("num_docs"), "per_source": meta.get("per_source"),
    }
