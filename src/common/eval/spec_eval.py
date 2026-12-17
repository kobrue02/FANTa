"""Load tokenizer-eval data through the data spec, refusing BOUQuET dev for reported results."""

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

REPORT_ROLE = "tokenizer_eval"
HELDOUT_PART = "mix_heldout"
PARALLEL_PARTS = ("bouquet_test", "flores_devtest")
DEFAULT_PARTS = (*PARALLEL_PARTS, HELDOUT_PART)
TUNING_ONLY_ROLES = ("tuning_dev",)
LEGACY_DEV_SOURCES = ("bouquet",)


class EvalDataError(ValueError):
    """The requested evaluation data is not allowed in a reported result."""


@dataclass
class EvalCorpora:
    parallel: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # part -> {canonical lang: text} groups
    docs: dict[str, list[str]] = field(default_factory=dict)  # canonical lang -> mix held-out documents
    report: Any = None
    parts: list[str] = field(default_factory=list)
    unmapped: dict[str, Any] = field(default_factory=dict)  # part -> {"excluded": {raw: ...}, "dropped_occurrences": {...}}
    data_cache: dict[str, Any] = field(default_factory=dict, compare=False)  # Empty means loaded directly, else cache dir and per-part keys.


def check_reportable_source(eval_data_source: str, reporting: bool) -> None:
    """Refuse to write BOUQuET dev results from a legacy --eval-data-source."""
    if reporting and eval_data_source in LEGACY_DEV_SOURCES:
        raise EvalDataError(
            f"--eval-data-source {eval_data_source!r} is BOUQuET DEV (tuning only): refusing to write a result file; "
            "use bouquet_test or --eval-data-source spec")


def assert_reportable(spec: Any, role: str = REPORT_ROLE) -> None:
    """Raise EvalDataError unless `role` is a reporting role without a tuning part."""
    if role in TUNING_ONLY_ROLES:
        raise EvalDataError(f"role {role!r} is tuning/early-stopping only and can not be evaluated for reporting")
    tuning = {(spec.corpora[p.corpus].source, p.split.hf_split) for _, p in spec.resolved_parts("tuning_dev") if p.corpus} \
        if "tuning_dev" in spec.roles else set()
    for owner, part in spec.resolved_parts(role):
        key = (spec.corpora[part.corpus].source, part.split.hf_split) if part.corpus else None
        if key in tuning or key == ("bouquet", "dev"):
            raise EvalDataError(f"{owner}.{part.name} reads {key[0]} {key[1]!r}: tuning data is not reportable")


def eval_view(spec: Any, parts: tuple[str, ...] | list[str]) -> Any:
    """Return the spec with tokenizer_eval cut to the named parts."""
    have = {p.name for p in spec.role(REPORT_ROLE).parts}
    missing = [p for p in parts if p not in have]
    if missing:
        raise EvalDataError(f"tokenizer_eval parts {missing} not in the spec (has {sorted(have)})")
    role = spec.role(REPORT_ROLE)
    kept = tuple(p for p in role.parts if p.name in parts)
    return dataclasses.replace(spec, roles={**spec.roles, REPORT_ROLE: dataclasses.replace(role, parts=kept)})


def unmapped_report(report: Any) -> dict[str, Any]:
    """Report per part the raw language keys excluded for lacking a canonical key."""
    out: dict[str, Any] = {}
    for part, norm in (report.normalization or {}).items():
        out[part] = {"excluded": norm.get("excluded", {}), "status_counts": norm.get("status_counts", {}),
                     "merged": norm.get("merged", {}), "collisions": len(norm.get("collisions", []))}
    return out


def env_cache_dir() -> str:
    return os.environ.get("SPEC_CACHE_DIR", "")


def env_cache_fallback() -> bool:
    return os.environ.get("SPEC_CACHE_FALLBACK", "").lower() in ("1", "true", "yes")


def load_eval_corpora(spec: Any, parts: tuple[str, ...] | list[str] = DEFAULT_PARTS, langs: list[str] | None = None,
                      num_groups: int | None = None, spec_cache_dir: str | None = None, spec_cache_fallback: bool | None = None,
                      **loader_kwargs: Any) -> EvalCorpora:
    """Validate the spec and load the named tokenizer_eval parts.

    Args:
        spec_cache_dir: read parts from the spec cache (default $SPEC_CACHE_DIR, empty = off).
        spec_cache_fallback: load directly with a warning when a cache is missing (default $SPEC_CACHE_FALLBACK).
    """
    from common.data.spec import loader, validate

    spec_cache_dir = env_cache_dir() if spec_cache_dir is None else spec_cache_dir
    spec_cache_fallback = env_cache_fallback() if spec_cache_fallback is None else spec_cache_fallback
    assert_reportable(spec)
    validate(spec).raise_if_errors()
    view = eval_view(spec, parts)
    assert_reportable(view)
    rep = loader.LoadReport(REPORT_ROLE, spec.spec_hash())
    out = EvalCorpora(report=rep, parts=list(parts))
    loader_kwargs.setdefault("order", "by_language")

    def take(item: Any) -> None:
        if item.role == "heldout":
            for lang, text in item.group.items():
                out.docs.setdefault(lang, []).append(text)
        elif not num_groups or len(out.parallel.get(item.part, [])) < num_groups:
            out.parallel.setdefault(item.part, []).append(dict(item.group))

    if not spec_cache_dir:
        for item in loader.iter_role(view, REPORT_ROLE, langs, report=rep, validate_spec=False, **loader_kwargs):
            take(item)
    else:
        from common.data.spec import cache

        out.data_cache = {"dir": os.path.expandvars(spec_cache_dir), "spec_hash": spec.spec_hash(), "parts": {}, "fallback_used": []}
        for declared in view.role(REPORT_ROLE).parts:  # Role order, like iter_role over the view.
            name = declared.name
            try:
                data = cache.load_role_cached(spec, REPORT_ROLE, spec_cache_dir, unit=name, langs=langs, order=loader_kwargs["order"])
            except cache.CacheError as e:
                if not spec_cache_fallback:
                    raise
                print(f"[spec_eval] WARNING: {e}\n[spec_eval] WARNING: --spec-cache-fallback: loading part {name} DIRECTLY "
                      "(slow, many open HF streams for mix_heldout)", flush=True)
                out.data_cache["fallback_used"].append(name)
                for item in loader.iter_role(cache.unit_view(spec, REPORT_ROLE, name), REPORT_ROLE, langs, report=rep,
                                             validate_spec=False, **loader_kwargs):
                    take(item)
                continue
            out.data_cache["parts"][name] = data.cache_info
            for item in data.items:
                take(item)
            for attr in ("items", "languages", "bytes", "ranges", "truncated", "normalization"):
                getattr(rep, attr).update(getattr(data.report, attr))
        out.data_cache["peak_rss_mb_after_load"] = round(cache.peak_rss_mb(), 1)
    out.unmapped = unmapped_report(rep)
    return out
