"""Report section of the vocabulary-size x allocation sweep (exploratory, not thesis results)."""

import os
import statistics
from typing import Any

from experiments import gates
from experiments.config.manifest import Manifest
from experiments.state import State
from experiments.config.vs_manifest import vs_of
from common.data.languages import lang_codes
from experiments.reports import formatting

# column -> (label, gates.extract spec, OOV column)
METRICS: dict[str, tuple[str, dict[str, str], bool]] = {
    "avg_compression": ("average compression (bytes/token, BOUQuET test, macro)", {"path": "avg_compression", "agg": "none"}, False),
    "gini": ("Gini of token cost across languages", {"path": "gini", "agg": "none"}, False),
    "token_parity_spread": ("token-parity spread", {"path": "token_parity_spread", "agg": "none"}, False),
    "fertility": ("fertility (tokens/word, BOUQuET test, macro)", {"path": "fertility.*", "agg": "mean"}, False),
    "heldout_compression": ("mix held-out compression (bytes/token, macro)", {"path": "eval_parts.mix_heldout.macro.mean_compression", "agg": "none"}, False),
    "oov_token_share": ("OOV token share (mix held-out, macro)", {"path": "eval_parts.mix_heldout.macro.mean_oov_token_share", "agg": "none"}, True),
    "oov_byte_share": ("OOV byte share (mix held-out, macro)", {"path": "eval_parts.mix_heldout.macro.mean_oov_byte_share", "agg": "none"}, True),
    "morph_f1": ("held-out morphology consistency F1 (macro)", {"path": "morphology.*.consistency_f1", "agg": "mean"}, False),
    "morph_med": ("held-out morphology MED (macro)", {"path": "morphology.*.med", "agg": "mean"}, False),
    "morphscore": ("MorphScore (macro)", {"path": "morphscore.macro_mean", "agg": "none"}, False),
    "morphscore_kept": ("MorphScore kept items", {"path": "morphscore.kept", "agg": "none"}, False),
    "morphscore_languages": ("MorphScore languages with kept items", {"path": "morphscore.per_language.*.kept", "agg": "count_positive"}, False),
}
DERIVED = {
    "tokens_per_kb": "tokens per KB (1024 bytes, BOUQuET test, macro)",
    "oov_worst15": "OOV token share, mean of the 15 worst languages (mix held-out)",
}
FANTA_ONLY = {"oov_token_share", "oov_byte_share", "oov_worst15"}
WORST_N = 15


def derived_metrics(payload: dict[str, Any] | None) -> tuple[dict[str, float | None], dict[str, float]]:
    """Returns tokens_per_kb, oov_worst15 and the mean OOV share per script of one tok_eval payload."""
    out: dict[str, float | None] = {"tokens_per_kb": None, "oov_worst15": None}
    by_script: dict[str, float] = {}
    if payload is None:
        return out, by_script
    comp = [v for v in (payload.get("per_lang_compression") or {}).values() if isinstance(v, (int, float)) and v > 0]
    if comp:
        out["tokens_per_kb"] = statistics.fmean(1024.0 / c for c in comp)
    per = ((payload.get("eval_parts") or {}).get("mix_heldout") or {}).get("per_language") or {}
    shares = {lang: r["oov_token_share"] for lang, r in per.items() if isinstance(r.get("oov_token_share"), (int, float))}
    if shares:
        out["oov_worst15"] = statistics.fmean(sorted(shares.values(), reverse=True)[:WORST_N])
        groups: dict[str, list[float]] = {}
        for lang, v in shares.items():
            groups.setdefault(lang_codes.script_of(lang), []).append(v)
        by_script = {s: statistics.fmean(v) for s, v in sorted(groups.items())}
    return out, by_script


def build(items: list[tuple[Manifest, State]]) -> dict[str, Any] | None:
    """Returns experiments, cells and warnings of the enabled vs_sweep blocks, or None."""
    exps, cells, warnings = [], [], []
    for m, st in items:
        vs = vs_of(m.raw)
        if vs is None:
            continue
        exps.append({"id": m.id, "embedding_dim": vs["embedding_dim"], "sizes": vs["sizes"], "allocations": vs["allocations"]})
        for name, rec in sorted(st.jobs.items()):
            meta = rec.get("meta") or {}
            if meta.get("role") == "vs_fanta_oov":
                cells += _fanta_cells(m, vs, name, meta, warnings)
    if not exps:
        return None
    return {"experiments": exps, "cells": cells, "warnings": sorted(set(warnings))}


def _fanta_cells(m: Manifest, vs: dict[str, Any], job: str, meta: dict[str, Any], warnings: list[str]) -> list[dict[str, Any]]:
    """Builds the FANTA cells: non-OOV metrics come from one tokenizer eval, OOV columns are per cell."""
    base_path = meta["base_eval"]
    base = gates.read_result(base_path) if os.path.exists(base_path) else None
    if base is None:
        warnings.append(f"{m.id}/{job}: shared FANTA metrics unavailable, tokenizer eval of the selected tokenizer not readable yet: {base_path}")
    base_derived, _ = derived_metrics(base)
    out = []
    for c in meta["cells"]:
        oov = gates.read_result(c["oov"]) if os.path.exists(c["oov"]) else None
        prov = formatting.read_json_dict(c["provenance"])
        realised = prov.get("realised_vocab_size") if prov else None
        cell: dict[str, Any] = {"experiment": m.id, "tokenizer": "fanta", "size": c["size"], "allocation": c["allocation"], "job": job, "shared_non_oov_metrics": True,
                                "realised_vocab_size": realised, "realised_differs": realised is not None and realised != c["size"],
                                "embedding_params": None if realised is None else 2 * realised * vs["embedding_dim"], "metrics": {}, "oov_by_script": {}}
        if oov is None:
            warnings.append(f"{m.id}/{job}: OOV result not readable yet: {c['oov']}")
        if realised is None:
            warnings.append(f"{m.id}/{job}: no provenance sidecar with realised_vocab_size at {c['provenance']}")
        elif cell["realised_differs"]:
            warnings.append(f"{m.id}/{job}: FANTA {c['allocation']} realised vocabulary {realised} != requested {c['size']}")
        for col, (_, spec, fanta_only) in METRICS.items():
            cell["metrics"][col] = gates.extract(spec, oov if fanta_only else base)
        d, by_script = derived_metrics(oov)
        cell["metrics"]["tokens_per_kb"] = base_derived["tokens_per_kb"]
        cell["metrics"]["oov_worst15"] = d["oov_worst15"]
        cell["oov_by_script"] = by_script
        if oov is not None and base is not None:  # the spans pass and the stage-0a eval must agree on held-out compression
            a = gates.extract(METRICS["heldout_compression"][1], base)
            b = (((oov.get("eval_parts") or {}).get("mix_heldout") or {}).get("macro") or {}).get("mean_compression")
            if a is not None and b is not None and abs(a - b) > 1e-6 * max(1.0, abs(a)):
                warnings.append(f"{m.id}/{job}: mix held-out compression of the cached spans ({b:.6f}) differs from the stage-0a eval ({a:.6f}) at V={c['size']}: not the same tokenizer pass?")
        out.append(cell)
    return out


def _table(title: str, cells: list[dict[str, Any]], sizes: list[int], rules: list[str], value: Any) -> list[str]:
    head = ["V", *rules]
    lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    by = {(c["size"], c["allocation"]): c for c in cells}
    for v in sizes:
        row = [str(v)]
        for r in rules:
            c = by.get((v, r))
            row.append("n/a" if c is None else formatting.fmt(value(c)) + ("*" if c["realised_differs"] else ""))
        lines.append("| " + " | ".join(row) + " |")
    return lines + [""]


def render_markdown(vs: dict[str, Any]) -> str:
    """Renders the `Vocabulary size x allocation` section."""
    lines = ["", "## Vocabulary size x allocation (exploratory, tokenizer level)", "",
             "`unconstrained` = global frequency; `equal_share` = V/L slots per language (per-language top V/L + top-up by turns); "
             "`fair` = the fair_vocab rule. FANTA uses ONE tokenizer: its compression, Gini, parity, "
             "fertility and morphology numbers are identical in every cell BY CONSTRUCTION (they are read from ONE evaluation of that tokenizer, the selected candidate's stage-0a tokenizer eval; only the "
             "OOV rows are computed per cell, from cached tokenizer spans and the cell's vocabulary). `*` = realised vocabulary size differs from V. "
             "Embedding+output parameters = 2 x realised |V| x d (FANTA: lookup rows only; hash slots and byte ids not included).", ""]
    for e in vs["experiments"]:
        lines += [f"### {e['id']} (d = {e['embedding_dim']})", ""]
        cells = [c for c in vs["cells"] if c["experiment"] == e["id"] and c["tokenizer"] == "fanta"]
        if not cells:
            continue
        rules = list(e["allocations"]["fanta"])
        lines += ["#### FANTA", ""]
        lines += _table("realised vocabulary size", cells, e["sizes"], rules, lambda c: c["realised_vocab_size"])
        lines += _table(f"embedding + output parameters (2*|V|*{e['embedding_dim']})", cells, e["sizes"], rules, lambda c: c["embedding_params"])
        names = {**{k: v[0] for k, v in METRICS.items()}, **DERIVED}
        for col, label in names.items():
            if not any(c["metrics"].get(col) is not None for c in cells):
                continue
            shared = col not in FANTA_ONLY
            lines += _table(label + (" [shared by construction: one tokenizer eval]" if shared else ""), cells, e["sizes"], rules, lambda c, col=col: c["metrics"].get(col))
        scripts = sorted({s for c in cells for s in c["oov_by_script"]})
        if scripts:
            cols = [(v, r) for v in e["sizes"] for r in rules]
            lines += ["**OOV token share by script group (mix held-out, mean over the script's languages)**", "",
                      "| script | " + " | ".join(f"{v}/{r}" for v, r in cols) + " |", "|" + "|".join("---" for _ in range(len(cols) + 1)) + "|"]
            by = {(c["size"], c["allocation"]): c for c in cells}
            for s in scripts:
                lines.append(f"| {s} | " + " | ".join(formatting.fmt(by[k]["oov_by_script"].get(s)) if k in by else "n/a" for k in cols) + " |")
            lines.append("")
    if vs["warnings"]:
        lines += ["### vs_sweep: missing or flagged", ""] + [f"- {w}" for w in vs["warnings"]] + [""]
    return "\n".join(lines)
