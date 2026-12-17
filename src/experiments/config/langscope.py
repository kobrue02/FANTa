"""Selects the training languages that the headline morphology metrics average over."""

import os
import statistics
from dataclasses import dataclass, field
from typing import Any

from common.data.languages import lang_codes
from common.data.spec import catalog
from experiments.config.manifest import Manifest

TRAIN_ROLE = "tokenizer_train_text"


@dataclass(frozen=True)
class Scope:
    languages: frozenset[str]  # canonical keys
    source: str


@dataclass
class Groups:
    """Per-language metric values split by training-language scope."""

    inside: dict[str, float] = field(default_factory=dict)
    outside: dict[str, float] = field(default_factory=dict)
    unmapped: list[str] = field(default_factory=list)
    everything: dict[str, float] = field(default_factory=dict)  # raw key -> value, unrestricted


def training_languages(spec_dict: dict[str, Any]) -> Scope:
    """Returns the training languages of the spec, falling back to the mix if a part cannot be resolved."""
    fallback = frozenset(lang_codes.CANONICAL)
    try:
        role = spec_dict["roles"][TRAIN_ROLE]
        langs: set[str] = set()
        for part in role["parts"]:
            sel = part["languages"]
            source = spec_dict["corpora"][part["corpus"]]["source"]
            expanded = catalog.expand_languages(tuple(sel) if isinstance(sel, list) else sel, source)
            if expanded is None:
                return Scope(fallback, f"fallback: part {part.get('name')} of {TRAIN_ROLE} selects '@all' (unresolvable): the {len(fallback)} mix languages")
            langs.update(c for c in (lang_codes.normalize_key(x) for x in expanded) if c)
        if not langs:
            return Scope(fallback, f"fallback: {TRAIN_ROLE} lists no languages: the {len(fallback)} mix languages")
        return Scope(frozenset(langs), f"role {TRAIN_ROLE} of spec {spec_dict.get('name')} ({len(langs)} languages)")
    except (KeyError, ValueError, TypeError) as e:
        return Scope(fallback, f"fallback: {TRAIN_ROLE} could not be resolved ({type(e).__name__}: {e}): the {len(fallback)} mix languages")


def scope_of(m: Manifest) -> Scope:
    """Returns the training-language scope of a manifest, cached per manifest hash."""
    key = (m.id, m.hash, os.getcwd())
    if key not in _SCOPES:
        from experiments import graph

        _SCOPES[key] = training_languages(graph.make_ctx(m).spec_dict)
    return _SCOPES[key]


_SCOPES: dict[tuple[str, str, str], Scope] = {}

def per_language(payload: dict[str, Any] | None, prefix: str, leaf: str, require_positive: str | None = None) -> dict[str, float]:
    """Returns {gold key: value} for `<prefix>.<key>.<leaf>`; require_positive skips languages whose counter is <= 0."""
    node: Any = payload
    for part in prefix.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    out: dict[str, float] = {}
    for key, v in (node or {}).items():
        if not isinstance(v, dict) or not isinstance(v.get(leaf), (int, float)) or isinstance(v.get(leaf), bool):
            continue
        if require_positive and not (v.get(require_positive) or 0) > 0:
            continue
        out[str(key)] = float(v[leaf])
    return out


def split(values: dict[str, float], scope: Scope) -> Groups:
    g = Groups(everything=dict(values))
    by_canon: dict[str, list[float]] = {}
    for key, v in values.items():
        canon = lang_codes.normalize_key(key)
        if canon is None:
            g.unmapped.append(key)
            continue
        by_canon.setdefault(canon, []).append(v)
    for canon, vs in by_canon.items():
        (g.inside if canon in scope.languages else g.outside)[canon] = statistics.fmean(vs)
    g.unmapped.sort()
    return g


def mean_or_none(values: Any) -> float | None:
    vals = list(values)
    return statistics.fmean(vals) if vals else None
