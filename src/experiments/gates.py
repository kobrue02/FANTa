"""Applies the manifest's gate rules to result JSONs."""

import json
import math
import os
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable

from common.utils import run_info
from experiments.reports import fullpicture as fp_mod
from experiments.config import langscope
from experiments.config.manifest import DERIVED_METRICS, Manifest
from experiments.state import State


class GateError(RuntimeError):
    """A gate cannot be decided."""


def read_result(path: str) -> dict[str, Any] | None:
    """Returns the metrics record of a result JSON, or None if the file is absent."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    body = {k: v for k, v in data.items() if not k.startswith("_")}
    return body[next(iter(body))] if len(body) == 1 and isinstance(next(iter(body.values())), dict) else body


def extract(spec: dict[str, Any], payload: dict[str, Any] | None) -> float | None:
    """Returns the value at a dotted path ('*' matches every key, then spec['agg'] applies), or None."""
    if payload is None:
        return None

    def walk(node: Any, parts: list[str]) -> list[float]:
        if not parts:
            return [float(node)] if isinstance(node, (int, float)) and not isinstance(node, bool) else []
        if not isinstance(node, dict):
            return []
        head, rest = parts[0], parts[1:]
        if head == "*":
            return [x for v in node.values() for x in walk(v, rest)]
        return walk(node[head], rest) if head in node else []

    vals = walk(payload, spec["path"].split("."))
    return aggregate_values(spec["agg"], vals)


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linearly interpolated percentile (q in [0, 1]) of an ascending list."""
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def aggregate_values(agg: str, vals: list[float]) -> float | None:
    """Aggregates the values a path collected; None if there are none."""
    if agg == "count_positive":  # a missing branch is None, an existing one counts and may be 0
        return float(sum(v > 0 for v in vals)) if vals else None
    if not vals:
        return None
    if agg == "mean":
        return statistics.fmean(vals)
    if agg == "min":
        return min(vals)
    if agg == "max":
        return max(vals)
    if agg in ("p10", "p90"):
        return percentile(sorted(vals), 0.1 if agg == "p10" else 0.9)
    if agg == "max_over_min":
        return max(vals) / min(vals) if min(vals) > 0 else None
    if agg == "max_over_median":
        med = statistics.median(vals)
        return max(vals) / med if med > 0 else None
    if agg == "per_kb":
        return 1024.0 / vals[0] if len(vals) == 1 and vals[0] > 0 else None
    return vals[0] if len(vals) == 1 else None


@dataclass
class Row:
    candidate: str
    metrics: dict[str, float | None]
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    passed: bool = True
    rank: int = 0
    kept: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class GateResult:
    gate: str
    rows: list[Row]
    keep: list[str]
    reference: str | None
    metric_names: list[str]


def _cmp(op: str, a: float, b: float) -> bool:
    return {">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}[op]


def _check(c: dict[str, Any], row: Row, ref: Row | None) -> tuple[str, bool, str]:
    v = row.metrics.get(c["metric"])
    if v is None:
        return c["name"], False, "missing"
    if c["compare"] == "absolute":
        shown, ok = f"{v:.4g}", _cmp(c["op"], v, c["value"])
    else:
        rv = ref.metrics.get(c["metric"]) if ref else None
        if rv is None:
            return c["name"], False, "reference missing"
        if c["compare"] == "ratio_to_reference":
            if rv == 0:
                return c["name"], False, "reference is 0"
            x = v / rv
        else:
            x = v - rv
        shown, ok = f"{x:.4g}", _cmp(c["op"], x, c["value"])
    return c["name"], ok, f"{shown} {c['op']} {c['value']:g}"


def _sort_key_value(item: dict[str, Any], row: Row) -> float:
    v = row.metrics.get(item["metric"])
    if v is None:
        return math.inf
    return -v if item["direction"] == "max" else v


def evaluate_gate(gate: str, rule: dict[str, Any], cands: dict[str, dict[str, float | None]], keep_n: int, metric_names: list[str]) -> GateResult:
    """Applies constraints, ranks the candidates and keeps the top `keep_n` passing ones."""
    rows = {name: Row(name, m) for name, m in cands.items()}
    ref_name = rule.get("reference")
    ref = rows.get(ref_name) if ref_name else None
    if ref_name and ref is None:
        raise GateError(f"{gate}: reference candidate {ref_name!r} has no results (candidates: {sorted(rows)})")
    for row in rows.values():
        row.checks = [_check(c, row, ref) for c in rule.get("constraints", [])]
        row.passed = all(ok for _, ok, _ in row.checks) and row.candidate not in rule.get("exclude", [])
        if row.candidate in rule.get("exclude", []):
            row.notes.append("excluded by the manifest")
    rank_by, ties, eps = rule["rank_by"], rule.get("tie_break", []), float(rule.get("tie_epsilon", 0.0))
    order = sorted(rows.values(), key=lambda r: (not r.passed, _sort_key_value(rank_by, r)))
    group, leader, prev_passed = 0, None, None
    groups: dict[str, int] = {}
    for r in order:
        v = _sort_key_value(rank_by, r)
        if leader is None or r.passed != prev_passed or (v == math.inf) != (leader == math.inf) or (v != math.inf and abs(v - leader) > eps):
            group, leader = group + 1, v
        prev_passed = r.passed
        groups[r.candidate] = group
    order.sort(key=lambda r: (not r.passed, groups[r.candidate], *[_sort_key_value(t, r) for t in ties], _sort_key_value(rank_by, r), r.candidate))
    keep = []
    for i, r in enumerate(order, 1):
        r.rank = i
        if r.passed and len(keep) < keep_n:
            r.kept = True
            keep.append(r.candidate)
        if r.metrics.get(rank_by["metric"]) is None:
            r.notes.append(f"rank metric {rank_by['metric']} missing")
    return GateResult(gate, order, keep, ref_name, metric_names)


def render_table(res: GateResult, extra: dict[str, dict[str, str]] | None = None) -> str:
    """Renders the ranked candidate table with constraint outcomes."""
    names = res.metric_names
    check_names = [c[0] for c in res.rows[0].checks] if res.rows else []
    head = ["rank", "candidate", *names, *check_names, "decision"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in res.rows:
        cells = [str(r.rank), r.candidate + (" (ref)" if r.candidate == res.reference else "")]
        cells += ["-" if r.metrics.get(n) is None else f"{r.metrics[n]:.4f}" for n in names]
        cells += [("PASS " if ok else "FAIL ") + val for _, ok, val in r.checks]
        cells.append(("KEEP" if r.kept else "drop") + (" [" + "; ".join(r.notes) + "]" if r.notes else ""))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---- state-file bound decisions ----


def candidate_runs(state: State, role: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Returns {candidate: {run: job record}} for jobs with meta role `role`."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in state.jobs.values():
        meta = rec.get("meta") or {}
        if meta.get("role") == role:
            out.setdefault(meta["candidate"], {})[meta.get("run", meta["candidate"])] = rec
    return out




def morph_metrics(m: Manifest, payload: dict[str, Any] | None, scope: langscope.Scope | None = None) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Returns (metrics, scope info) with the morphology headlines restricted to the training languages.

    `*_all` is unrestricted and `*_outside_mix` covers the rest; MorphScore skips languages with kept == 0.
    """
    scope = scope or langscope.scope_of(m)
    out: dict[str, float | None] = {}
    info: dict[str, Any] = {"scope": scope.source, "in": set(), "out": set(), "unmapped": set()}
    heads = (("morph_f1", "morphology", "consistency_f1", None), ("morph_med", "morphology", "med", None), ("morph_precision", "morphology", "precision", None),
             ("morph_recall", "morphology", "recall", None), ("morphscore", "morphscore.per_language", "morphscore", "kept"))
    for head, prefix, leaf, req in heads:
        if head not in m["metrics"]:
            continue
        g = langscope.split(langscope.per_language(payload, prefix, leaf, req), scope)
        out[head] = langscope.mean_or_none(g.inside.values())
        out[f"{head}_all"] = langscope.mean_or_none(g.everything.values())
        out[f"{head}_outside_mix"] = langscope.mean_or_none(g.outside.values())
        if head == "morph_f1":
            out["morph_languages_in_mix"], out["morph_languages_outside_mix"] = float(len(g.inside)), float(len(g.outside))
        info["in"] |= set(g.inside)
        info["out"] |= set(g.outside)
        info["unmapped"] |= set(g.unmapped)
    return out, info


def run_metrics(m: Manifest, rec: dict[str, Any], tags: tuple[str, ...]) -> dict[str, float | None]:
    """Returns every manifest metric whose file tag is in `tags`."""
    files = (rec.get("meta") or {}).get("files", {})
    out: dict[str, float | None] = {}
    for name, spec in m["metrics"].items():
        if spec["file"] in tags and spec["file"] in files:
            out[name] = extract(spec, read_result(files[spec["file"]]))
    if "tok_eval" in tags and "tok_eval" in files and any(n in m["metrics"] for n in ("morph_f1", "morph_med", "morph_precision", "morph_recall", "morphscore")):
        out.update(morph_metrics(m, read_result(files["tok_eval"]))[0])
    return out


def aggregate(runs: dict[str, dict[str, float | None]]) -> tuple[dict[str, float | None], dict[str, float]]:
    """Returns mean and standard deviation over seeds per metric."""
    names = {n for r in runs.values() for n in r}
    mean: dict[str, float | None] = {}
    std: dict[str, float] = {}
    for n in sorted(names):
        vals = [r[n] for r in runs.values() if r.get(n) is not None]
        mean[n] = statistics.fmean(vals) if vals else None
        std[n] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def missing_results(state: State, stage: str, role: str) -> list[str]:
    """Returns the missing output files of the stage's `role` jobs."""
    return [o for rec in state.jobs.values() if rec.get("stage") == stage and (rec.get("meta") or {}).get("role") == role
            for o in rec.get("outputs", []) if not os.path.exists(o)]


def _write_decision(m: Manifest, gate: str, decision: dict[str, Any], table: str) -> None:
    d = os.path.join(m.path_of("state_root"), "run", "decisions")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{gate}.json"), "w") as f:
        json.dump(decision, f, indent=1, default=str)
    with open(os.path.join(d, f"{gate}.md"), "w") as f:
        f.write(f"# {gate} decision ({decision['decided_at']})\n\nmanifest {m.path} hash {m.hash}\n\n{table}\n")


def rule_metric_names(rule: dict[str, Any]) -> list[str]:
    """Returns the metric names a gate rule uses."""
    names = [c["metric"] for c in rule.get("constraints", [])] + [rule["rank_by"]["metric"]] + [t["metric"] for t in rule.get("tie_break", [])]
    return list(dict.fromkeys(names))


def check_manual(gate: str, chosen: list[str], valid: list[str], limit: int, exact: bool = False, refused: dict[str, str] | None = None) -> list[str]:
    """Validates a manual --keep or --promote selection.

    Args:
        limit: maximum number of ids (the exact number if `exact`).
        refused: ids rejected with the given reason.
    """
    refused = refused or {}
    for c in chosen:
        if c in refused:
            raise GateError(f"{gate}: {c!r} is not selectable ({refused[c]}); valid ids: {', '.join(valid)}")
        if c not in valid:
            raise GateError(f"{gate}: unknown candidate {c!r}; valid ids: {', '.join(valid)}")
    if len(set(chosen)) != len(chosen):
        raise GateError(f"{gate}: duplicate ids in {chosen}")
    if not chosen:
        raise GateError(f"{gate}: the manual selection is empty")
    if len(chosen) > limit or (exact and len(chosen) != limit):
        raise GateError(f"{gate}: {len(chosen)} id(s) given, the manifest allows {'exactly ' if exact else 'at most '}{limit} (gates.{gate}); valid ids: {', '.join(valid)}")
    return chosen


def _seed_rows(per_run: dict[str, dict[str, float | None]], recs: dict[str, dict[str, Any]], cand: str, kind: str, extra: dict[str, float | None] | None = None) -> list[fp_mod.Row]:
    out = []
    for run, mm in sorted(per_run.items()):
        out.append(fp_mod.Row(cand, kind, str((recs[run].get("meta") or {}).get("seed", run)), run, {**mm, **(extra or {})}))
    return out


def decide_grid(m: Manifest, state: State, allow_partial: bool = False, manual_keep: list[str] | None = None) -> tuple[GateResult, dict[str, Any], str]:
    """Decides G0a over seed-averaged grid cells; `manual_keep` overrides the rule."""
    rule = m["gates"]["G0a"]
    if rule.get("seed_agg", "mean") != "mean":
        raise GateError(f"gates.G0a.seed_agg {rule['seed_agg']!r} is not implemented (only 'mean')")
    miss = missing_results(state, "0a_grid", "tok_eval")
    if miss and not allow_partial:
        raise GateError(f"G0a: {len(miss)} evaluation result(s) are missing, e.g. {miss[:2]}; wait for stage 0a_grid or pass --allow-partial")
    by_cand = candidate_runs(state, "tok_eval")
    cands, stds, per_run = {}, {}, {}
    for cand, runs in by_cand.items():
        rm = {r: run_metrics(m, rec, ("tok_eval",)) for r, rec in runs.items()}
        per_run[cand] = rm
        cands[cand], stds[cand] = aggregate(rm)
    all_names = [n for n, s in m["metrics"].items() if s["file"] == "tok_eval"] + [n for n in DERIVED_METRICS if any(n in v for v in cands.values())]
    bpe = cands.pop("bpe", None)
    # comparison cells are removed before the rule runs, so they cannot change the G0a selection
    comparison = {c: cands.pop(c) for c in [c for c in cands if any((r.get("meta") or {}).get("comparison_only") for r in by_cand[c].values())]}
    if not cands:
        raise GateError("G0a: no tok_eval results in the state file")
    rule_names = rule_metric_names(rule)
    res = evaluate_gate("G0a", rule, cands, rule["max_keep"], rule_names)
    table = render_table(res)
    if comparison:
        ref_row = next((r for r in res.rows if r.candidate == res.reference), None)
        lines = ["", "comparison cells (reported only: not ranked, never kept; constraints shown against the reference):"]
        for c in sorted(comparison):
            row = Row(c, comparison[c])
            checks = [_check(k, row, ref_row) for k in rule.get("constraints", [])]
            lines.append(f"  {c}: " + "  ".join(f"{n}={comparison[c][n]:.4f}" for n in rule_names if comparison[c].get(n) is not None)
                         + ("  | " + "; ".join(f"{'PASS' if ok else 'FAIL'} {nm} {val}" for nm, ok, val in checks) if checks else ""))
        table += "\n" + "\n".join(lines)
    suggestion = "rule suggests: KEEP " + (", ".join(res.keep) or "nothing") + f" (max {rule['max_keep']}); the rule decides only under --auto-gates; choose yourself with: decide --gate G0a --keep <ids> [--apply]"
    # the full picture with all metrics, references and per-seed rows
    suggested = {r.candidate: ("KEEP" if r.kept else "drop") for r in res.rows}
    fp = fp_mod.FullPicture("G0a", fp_mod.ordered(all_names), [fp_mod.Row(r.candidate, "candidate", metrics=cands[r.candidate], suggested=suggested[r.candidate]) for r in res.rows],
                            suggestion=suggestion)
    fp.std_rows = [fp_mod.Row(r.candidate, "candidate", "std", metrics=dict(stds[r.candidate])) for r in res.rows]
    for r in res.rows:
        fp.seed_rows += _seed_rows(per_run[r.candidate], by_cand[r.candidate], r.candidate, "candidate")
    if bpe:
        fp.mean_rows.append(fp_mod.Row("bpe", "reference", metrics=bpe))
        fp.std_rows.append(fp_mod.Row("bpe", "reference", "std", metrics=dict(stds["bpe"])))
        fp.seed_rows += _seed_rows(per_run["bpe"], by_cand["bpe"], "bpe", "reference")
    for c in sorted(comparison):
        fp.mean_rows.append(fp_mod.Row(c, "comparison", metrics=comparison[c]))
        fp.std_rows.append(fp_mod.Row(c, "comparison", "std", metrics=dict(stds[c])))
        fp.seed_rows += _seed_rows(per_run[c], by_cand[c], c, "comparison")
    fp.notes = [f"BPE reference row and comparison cells (not selectable) are included. Morphology columns are restricted to the training languages (see report header); *_all / *_outside_mix are the other groupings."]
    fp_mod.write(os.path.join(m.path_of("state_root"), "run", "decisions"), fp)
    table = fp_mod.render(fp) + "\n## the rule's compact table (the suggestion)\n\n" + table
    if manual_keep:
        chosen = check_manual("G0a", manual_keep, sorted(cands), rule["max_keep"], refused={**{c: "comparison-only cell" for c in comparison}, **({"bpe": "the BPE reference"} if bpe else {})})
    else:
        chosen = res.keep
        if not chosen:
            raise GateError("G0a: no candidate satisfies the constraints; nothing to keep (review the table and the rule, or choose with --keep):\n" + table)
    keep = []
    for cand in chosen:
        runs = per_run[cand]
        # take the seed closest to the cell mean, since picking the best seed would be optimistic
        mean_v = _sort_key_value(rule["rank_by"], Row(cand, cands[cand]))
        best = sorted(runs, key=lambda r: (abs(_sort_key_value(rule["rank_by"], Row(r, runs[r])) - mean_v), r))[0]
        keep.append({"candidate": cand, "run": best, "run_selection": "rank metric closest to the seed mean", "metrics": cands[cand], "seed_std": stds[cand]})
    decision = {"gate": "G0a", "keep": keep, "rule": rule, "ranked": [r.candidate for r in res.rows], "partial": bool(miss), "reference": res.reference,
                "comparison_cells": comparison, "manual": bool(manual_keep), "chosen": [k["candidate"] for k in keep], "rule_suggestion": list(res.keep),
                "decided_at": run_info.utc_now(), "manifest_hash": m.hash}
    if manual_keep:
        table = f"MANUAL selection: keep {', '.join(chosen)} (the rule suggested: {', '.join(res.keep) or 'nothing'})\n\n" + table
    return res, decision, table


def decide_finalists(m: Manifest, state: State, allow_partial: bool = False, manual_promote: list[str] | None = None,
                     allow_fewer: bool = False) -> tuple[GateResult, dict[str, Any], str]:
    """Decides G0b over the G0a keepers; `manual_promote` overrides the rule, in rank order."""
    rule = m["gates"]["G0b"]
    g0a = state.decisions.get("G0a")
    if not g0a:
        raise GateError("G0b needs the G0a decision (run: decide --gate G0a --apply)")
    miss = missing_results(state, "0b", "postharvest")
    if miss and not allow_partial:
        raise GateError(f"G0b: post-harvest evaluation result(s) missing, e.g. {miss[:2]}; wait for stage 0b or pass --allow-partial")
    tok, post = candidate_runs(state, "tok_eval"), candidate_runs(state, "postharvest")
    cands, seed_rows, bpe = {}, [], None
    for k in g0a["keep"]:
        c = k["candidate"]
        post_vals: dict[str, float | None] = {}
        for rec in post.get(c, {}).values():
            post_vals.update(run_metrics(m, rec, ("postharvest",)))
        vals: dict[str, float | None] = dict(post_vals)
        if k["run"] in tok.get(c, {}):
            vals.update(run_metrics(m, tok[c][k["run"]], ("tok_eval",)))
        cands[c] = vals
        seed_rows += _seed_rows({r: run_metrics(m, rec, ("tok_eval",)) for r, rec in tok.get(c, {}).items()}, tok.get(c, {}), c, "candidate", post_vals)
    if "bpe" in tok:
        bm = {r: run_metrics(m, rec, ("tok_eval",)) for r, rec in tok["bpe"].items()}
        bpe = aggregate(bm)[0]
        seed_rows += _seed_rows(bm, tok["bpe"], "bpe", "reference")
    all_names = [n for n in [*m["metrics"], *DERIVED_METRICS] if any(n in v for v in [*cands.values(), *([bpe] if bpe else [])])]
    res = evaluate_gate("G0b", rule, cands, rule["promote"], [n for n in rule_metric_names(rule) if n in all_names] or rule_metric_names(rule))
    suggested = {r.candidate: ("PROMOTE" if r.kept else "drop") for r in res.rows}
    fp = fp_mod.FullPicture("G0b", fp_mod.ordered(all_names), [fp_mod.Row(r.candidate, "candidate", metrics=cands[r.candidate], suggested=suggested[r.candidate]) for r in res.rows],
                            seed_rows=seed_rows, suggestion="rule suggests: PROMOTE " + (", ".join(res.keep) or "nothing") + f" (exactly {rule['promote']}; the first is the best FANTA); "
                            "choose yourself with: decide --gate G0b --promote <ids in rank order> [--allow-fewer] [--apply]")
    if bpe:
        fp.mean_rows.append(fp_mod.Row("bpe", "reference", metrics=bpe))
    fp.notes = ["Candidate rows = the G0a keepers on their chosen checkpoint's tok_eval run plus their post-harvest OOV numbers; per-seed rows are in the CSV."]
    fp_mod.write(os.path.join(m.path_of("state_root"), "run", "decisions"), fp)
    table = fp_mod.render(fp) + "\n## the rule's compact table (the suggestion)\n\n" + render_table(res)
    if manual_promote:
        chosen = check_manual("G0b", manual_promote, [k["candidate"] for k in g0a["keep"]], rule["promote"], exact=not allow_fewer)
    else:
        chosen = res.keep
        if not chosen:
            raise GateError("G0b: no finalist satisfies the constraints (review the table, or choose with --promote):\n" + table)
    runs = {k["candidate"]: k["run"] for k in g0a["keep"]}
    decision = {"gate": "G0b", "promote": [{"candidate": c, "run": runs[c], "metrics": cands[c]} for c in chosen], "rule": rule,
                "ranked": [r.candidate for r in res.rows], "partial": bool(miss), "manual": bool(manual_promote), "chosen": list(chosen), "rule_suggestion": list(res.keep),
                "decided_at": run_info.utc_now(), "manifest_hash": m.hash}
    if manual_promote:
        table = f"MANUAL selection: promote {', '.join(chosen)} in this rank order (the rule suggested: {', '.join(res.keep) or 'nothing'})\n\n" + table
    return res, decision, table


WEIGHT_NAMES = ("lambda_fair", "lambda_rate", "target_rate_anchor")


def wandb_sweep_runs(sweep_path: str, objective: str) -> list[dict[str, Any]]:
    """Fetches finished W&B sweep trials; needs network and login.

    Not verified on the cluster; `decide --weights` is the offline alternative.
    """
    import wandb

    runs = wandb.Api().sweep(sweep_path).runs
    return [{"name": r.name, "config": dict(r.config), "objective": r.summary.get(objective), "state": r.state, "steps": r.summary.get("_step")} for r in runs]


def weights_of(config: dict[str, Any]) -> dict[str, float] | None:
    out = {}
    for k in WEIGHT_NAMES:
        v = config.get(k, config.get(k.replace("_", "-")))
        if isinstance(v, dict) and "value" in v:
            v = v["value"]
        if v is None:
            return None
        out[k] = float(v)
    return out


def decide_sweep(m: Manifest, state: State, fetch: Callable[[str, str], list[dict[str, Any]]] | None = None,
                 manual: dict[str, float] | None = None) -> tuple[dict[str, Any], str]:
    """Decides G0a_i from the best finished trial or manual weights."""
    rule = m["gates"]["G0a_i"]
    if manual:
        if set(manual) != set(WEIGHT_NAMES):
            raise GateError(f"--weights must give exactly {WEIGHT_NAMES}")
        dec = {"gate": "G0a_i", "weights": manual, "source": "manual", "trial": None, "objective": None, "n_trials": None}
        return {**dec, "decided_at": run_info.utc_now(), "manifest_hash": m.hash}, f"manual weights {manual}"
    path = state.decisions.get("sweep", {}).get("path") or m["sweep"]["sweep_path"]
    if not path:
        raise GateError("G0a_i: no grid search path (stage 0a_sweep has not registered one); give decide --weights ...")
    runs = (fetch or wandb_sweep_runs)(path, rule["objective"])
    floor = int(rule.get("min_logged_steps", 0))
    done = [r for r in runs if r.get("objective") is not None and r.get("state") in ("finished", None) and (r.get("steps") is None or r["steps"] >= floor)]
    if len(done) < rule["min_trials"]:
        raise GateError(f"G0a_i: only {len(done)} finished trial(s) with {rule['objective']}, need {rule['min_trials']} (manifest gates.G0a_i.min_trials)")
    usable = [(r, weights_of(r["config"])) for r in done]
    usable = [(r, w) for r, w in usable if w]
    if not usable:
        raise GateError("G0a_i: no finished trial exposes lambda_fair/lambda_rate/target_rate_anchor in its config")
    best, w = sorted(usable, key=lambda x: x[0]["objective"] * (1 if rule["direction"] == "min" else -1))[0]
    top = sorted(usable, key=lambda x: x[0]["objective"] * (1 if rule["direction"] == "min" else -1))[:5]
    text = "top trials by " + rule["objective"] + ":\n" + "\n".join(f"  {r['name']}: {r['objective']:.5g}  {ww}" for r, ww in top)
    dec = {"gate": "G0a_i", "weights": w, "source": "wandb", "sweep": path, "trial": best["name"], "objective": best["objective"], "n_trials": len(done)}
    return {**dec, "decided_at": run_info.utc_now(), "manifest_hash": m.hash}, text


def decide_confirm(m: Manifest, state: State, rank: int | None = None, ablation_label: str | None = None, ablation_override: dict[str, Any] | None = None,
                   accept_placeholders: bool = False, allow_partial: bool = False) -> tuple[dict[str, Any], str]:
    """Decides G1: the best FANTA rank and the stage-2 ablation."""
    from experiments.reports import report as report_mod

    g0b = state.decisions.get("G0b")
    if not g0b:
        raise GateError("G1 needs the G0b decision")
    rule = m["gates"]["G1"]
    miss = missing_results(state, "1", "pretrain") + [o for rec in state.jobs.values() if rec.get("stage") == "1" and (rec.get("meta") or {}).get("role") in ("bpb", "lm")
                                                       for o in rec.get("outputs", []) if not os.path.exists(o)]
    if miss and not allow_partial:
        raise GateError(f"G1: {len(miss)} stage-1 result(s) are missing, e.g. {miss[:2]}; wait for stage 1 or pass --allow-partial")
    rep = report_mod.build([(m, state)])
    rows = {r["row"]: r for r in rep["rows"]}
    promoted = [p["candidate"] for p in g0b["promote"]]
    col = rule["rank_column"]
    vals = {c: (rows.get(c, {}).get("metrics", {}) or {}).get(col) for c in promoted}
    have = {c: v for c, v in vals.items() if v is not None}
    auto = None
    if have:
        best = sorted(have, key=lambda c: (have[c] * (1 if rule["direction"] == "min" else -1), promoted.index(c)))[0]
        auto = promoted.index(best) + 1
    chosen = rank or auto or m["confirm"]["fanta_rank"]
    if not 1 <= chosen <= len(promoted):
        raise GateError(f"G1: fanta rank {chosen} outside 1..{len(promoted)}")
    abl = dict(m["confirm"]["ablation"])
    if ablation_label or ablation_override:
        abl.update(label=ablation_label or abl["label"], config_overrides=ablation_override or abl["config_overrides"], placeholder=False)
    wanted = [*promoted, "bpe"]
    fp = fp_mod.FullPicture("G1", fp_mod.ordered([c for c in rep["columns"]]), [
        fp_mod.Row(r["row"], "reference" if r["tokenizer"] == "bpe" else "run", metrics={c: r["metrics"].get(c) for c in rep["columns"]}) for r in rep["rows"] if r["tokenizer"] in wanted],
        suggestion=f"automatic best by {col} ({rule['direction']}): " + (f"G0b rank {auto} ({promoted[auto - 1]})" if auto else "n/a (no values)")
        + "; choose yourself with: decide --gate G1 --fanta-rank <N> [--ablation-label L --ablation-override k=v] [--apply]")
    fp.notes = ["Every stage-1 column of the report for the promoted FANTA tokenizers and the BPE reference: tokenizer metrics, bits/byte per source, lm-eval, SIB-200, compute basis."]
    fp_mod.write(os.path.join(m.path_of("state_root"), "run", "decisions"), fp)
    lines = [f"| G0b rank | tokenizer | {col} |", "|---|---|---|"] + [f"| {i + 1} | {c} | {'-' if vals[c] is None else format(vals[c], '.4f')} |" for i, c in enumerate(promoted)]
    lines.append(f"\nautomatic best by {col} ({rule['direction']}): " + (f"rank {auto} ({promoted[auto - 1]})" if auto else "n/a (no values)") + f"; recorded choice: rank {chosen} ({promoted[chosen - 1]})")
    lines.append(f"stage-2 ablation: {abl['label']} {abl['config_overrides']} on the {abl['model']} (placeholder: {abl['placeholder']})")
    if abl["enabled"] and abl["placeholder"] and not accept_placeholders:
        lines.append("WARNING: the ablation is still a PLACEHOLDER: stage 2 will not launch until you set it (--ablation-label/--ablation-override) or pass --accept-placeholders")
    dec = {"gate": "G1", "fanta_rank": chosen, "fanta": promoted[chosen - 1], "automatic_rank": auto, "rank_column": col, "values": vals, "ablation": abl,
           "accepted_placeholders": bool(accept_placeholders), "partial": bool(miss), "decided_at": run_info.utc_now(), "manifest_hash": m.hash}
    return dec, fp_mod.render(fp) + "\n## G1 choice\n\n" + "\n".join(lines)


def apply_decision(m: Manifest, state: State, gate: str, decision: dict[str, Any], table: str, auto: bool) -> None:
    decision = {**decision, "auto": auto}
    _write_decision(m, gate, decision, table)
    state.decide(gate, decision)
