"""Summary table of tokenizer and model metrics across experiments."""

import json
import os
import statistics
from typing import Any

import yaml

from common.wandb_utils import registry as wandb_registry
from experiments import gates
from experiments.config import wandb_wiring
from experiments.config.manifest import Manifest, morphscore_of, spec_cache_of
from experiments.state import State
from experiments.reports import formatting


class ReportError(RuntimeError):
    """The inputs of a report must not be combined."""


def check_not_mixed(items: list[tuple[Manifest, State]]) -> None:
    kinds = {m["kind"] for m, _ in items}
    if len(kinds) > 1:
        raise ReportError(f"refusing to mix smoke and real experiments in one report ({sorted(m.id + ':' + m['kind'] for m, _ in items)})")
    for m, st in items:
        outs = [o for r in st.jobs.values() for o in r.get("outputs", [])]
        bad = [o for o in outs if ("smoke" in o) != (m["kind"] == "smoke")]
        if bad:
            raise ReportError(f"{m.id} is a {m['kind']} experiment but its state lists output paths of the other kind, e.g. {bad[0]}")


def _acc(results: dict[str, Any], prefix: str) -> float | None:
    """Accuracy of a harness entry, else the mean over `<prefix>_*` subtasks."""
    for key in ("acc,none", "acc_norm,none", "acc"):
        if isinstance(results.get(prefix), dict) and isinstance(results[prefix].get(key), (int, float)):
            return float(results[prefix][key])
    vals = [float(v[k]) for t, v in results.items() if t.startswith(prefix + "_") and isinstance(v, dict) for k in ("acc,none", "acc") if isinstance(v.get(k), (int, float))]
    return statistics.fmean(vals) if vals else None


def model_metrics(tag: str, data: dict[str, Any], tasks: list[str]) -> dict[str, float | None]:
    """Returns {column: value} for one result file of kind `tag`."""
    kind, _, rest = tag.partition(":")
    if kind == "bpb":
        return {f"bpb_{rest}": data.get("pooled_bits_per_byte")}
    results = data.get("results", {}) if isinstance(data.get("results"), dict) else {}
    if tag == "lm:tasks":
        return {f"lm_{t}": _acc(results, t) for t in tasks}
    if kind == "lm":  # rest is sib_zero_shot or sib_in_language
        n = sum(1 for t in results if t.startswith("sib200_"))
        return {rest: _acc(results, "sib200"), f"n_{rest}": float(n)}
    return {}


def load_json(path: str) -> dict[str, Any] | None:
    d = formatting.read_json_dict(path)
    return None if d is None else {k: v for k, v in d.items() if k != "_provenance"}


PARITY = ("tokens", "steps", "text_bytes", "tokens_per_byte")


def parity_metrics(meta: dict[str, Any]) -> tuple[dict[str, float | None], str | None]:
    """Returns (parity columns, reason if incomplete) for one pretraining run.

    tokens = steps x batch x accumulation x GPUs x seq_len.
    """
    out: dict[str, float | None] = {k: None for k in PARITY}
    try:
        with open(meta["config"]) as f:
            cfg = yaml.safe_load(f)
        steps = float(cfg["total_steps"])
        per_step = float(cfg["seq_len"]) * float(cfg["per_device_batch_size"]) * float(cfg["grad_accum_steps"]) * float(meta["gpus"])
    except (KeyError, OSError, TypeError, ValueError) as e:
        return out, f"config {meta.get('config')} unreadable ({type(e).__name__})"
    out["steps"], out["tokens"] = steps, steps * per_step
    try:
        with open(meta["shards_meta"]) as f:
            sm = json.load(f)
        per_lang = sm.get("per_language") or sm.get("lang_counts") or {}
        corpus_bytes = float(sum(v["bytes"] for v in per_lang.values()))
        tpb = float(sm["total_tokens"]) / corpus_bytes
    except (KeyError, OSError, TypeError, ValueError, ZeroDivisionError) as e:
        return out, f"shards_meta {meta.get('shards_meta')} gives no tokens/byte ({type(e).__name__})"
    out["tokens_per_byte"], out["text_bytes"] = tpb, out["tokens"] / tpb
    return out, None


DATA_KEYS = ("final/data_docs", "final/data_bytes", "final/data_languages")


def data_volume(role: str, rec: dict[str, Any]) -> tuple[dict[str, float | None], str | None]:
    """Returns (documents, bytes and languages of a tokenizer's training data, reason if unavailable)."""
    pre = "seg" if role == "seg_train" else "data"
    out: dict[str, float | None] = {f"{pre}_docs": None, f"{pre}_bytes": None, f"{pre}_languages": None}
    suffix = ".result.json" if role == "seg_train" else ".provenance.json"
    path = next((o for o in rec.get("outputs", []) if o.endswith(suffix)), None)
    data = load_json(path) if path else None
    if data is None:
        return out, f"{path or suffix + ' (not declared)'} not readable yet"
    if role == "seg_train":
        td = (data.get("training_data") or {}).get("tokenizer_train_text")
        if not td:
            return out, "tokenizer result has no training_data.tokenizer_train_text"
        out["seg_docs"], out["seg_languages"] = float(td["items"]), float(td["languages"])
        return out, "tokenizer result has no byte totals (seg_bytes)"
    block = data.get("harvest") if role == "harvest" else data.get("final")
    if not isinstance(block, dict) or not all(k in block for k in DATA_KEYS):
        return out, "provenance sidecar predates the final/data_* keys"
    out.update({"data_docs": float(block[DATA_KEYS[0]]), "data_bytes": float(block[DATA_KEYS[1]]), "data_languages": float(block[DATA_KEYS[2]])})
    return out, None


def _cache_state(m: Manifest, st: State) -> str:
    """One line on the spec cache and its data_cache jobs."""
    jobs = {n: r.get("status", "?") for n, r in st.jobs.items() if r.get("jtype") == "data_cache"}
    return f"{spec_cache_of(m.raw)['dir']} ({', '.join(f'{n}: {s}' for n, s in sorted(jobs.items())) or 'data_cache jobs not submitted yet'})"


def row_label(tokenizer: str, seed: int, suffix: str) -> str:
    return " ".join(x for x in [tokenizer, f"[s{seed}]" if seed else "", suffix] if x)


def build(items: list[tuple[Manifest, State]]) -> dict[str, Any]:
    """Returns {columns, rows, warnings, experiments, links} of the report."""
    check_not_mixed(items)
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    warnings: list[str] = []
    tok_cols: list[str] = []
    model_cols: list[str] = []
    links: dict[str, str] = {}
    scopes: dict[str, dict[str, Any]] = {}
    caches: dict[str, str] = {}
    for m, st in items:
        entity = m["wandb"]["entity"]
        links[m.id] = {k: f"https://wandb.ai/{entity}/{proj}/groups/{m.id}" for k, proj in m["wandb"]["projects"].items()}  # type: ignore[assignment]
        if spec_cache_of(m.raw):
            caches[m.id] = _cache_state(m, st)
        tasks = list(m["evals"]["lm_eval"]["tasks"])
        by_cand = gates.candidate_runs(st, "tok_eval")
        for cand, runs in by_cand.items():
            vals = {r: gates.run_metrics(m, rec, ("tok_eval",)) for r, rec in runs.items()}
            mean, _ = gates.aggregate(vals)
            row = rows.setdefault((m.id, row_label(cand, 0, "")), {"row": row_label(cand, 0, ""), "experiment": m.id, "tokenizer": cand, "spec_hashes": set(), "metrics": {}})
            row["metrics"].update(mean)
            row["morph_mode"] = next(((rec.get("meta") or {}).get("morph_mode") for rec in runs.values() if (rec.get("meta") or {}).get("morph_mode")), "-")  # pseudo | context | both | none
            row["runs"] = sorted(runs)
            row["spec_hashes"] |= {r.get("spec_hash", "") for r in runs.values()}
            tok_cols += list(mean)
            if "morph_f1" in m["metrics"]:  # record which languages the headline averages over
                sc = scopes.setdefault(m.id, {"scope": None, "in": set(), "out": set(), "unmapped": set()})
                for rec in runs.values():
                    path = (rec.get("meta") or {}).get("files", {}).get("tok_eval", "")
                    payload = gates.read_result(path) if path and os.path.exists(path) else None
                    if payload is not None:
                        info = gates.morph_metrics(m, payload)[1]
                        sc["scope"] = info["scope"]
                        for k in ("in", "out", "unmapped"):
                            sc[k] |= info[k]
            if morphscore_of(m.raw):  # explain an empty MorphScore column
                for r, rec in runs.items():
                    payload = gates.read_result((rec.get("meta") or {}).get("files", {}).get("tok_eval", "")) if os.path.exists((rec.get("meta") or {}).get("files", {}).get("tok_eval", "")) else None
                    if payload is None:
                        continue
                    ms = payload.get("morphscore")
                    if ms is None:
                        warnings.append(f"{m.id}/{cand}/{r}: morphscore missing (the result has no `morphscore` key: eval run without --morphscore?)")
                    elif not ms.get("kept"):
                        warnings.append(f"{m.id}/{cand}/{r}: morphscore has no kept items (languages without tokenizer: {ms.get('languages_without_tokenizer')}; check the gold dir/sources)")
            miss = [o for rec in runs.values() for o in rec.get("outputs", []) if not os.path.exists(o)]
            warnings += [f"{m.id}/{cand}: missing {o}" for o in miss]
        for cand, runs in gates.candidate_runs(st, "postharvest").items():
            for rec in runs.values():
                vals = gates.run_metrics(m, rec, ("postharvest",))
                row = rows.setdefault((m.id, row_label(cand, 0, "")), {"row": row_label(cand, 0, ""), "experiment": m.id, "tokenizer": cand, "spec_hashes": set(), "metrics": {}})
                row["metrics"].update(vals)
                tok_cols += list(vals)
        for name, rec in st.jobs.items():
            meta = rec.get("meta") or {}
            if meta.get("role") in ("bpe_train", "harvest", "seg_train"):  # the tokenizer's own training data volume
                label = row_label(meta["candidate"], 0, "")
                row = rows.setdefault((m.id, label), {"row": label, "experiment": m.id, "tokenizer": meta["candidate"], "spec_hashes": set(), "metrics": {}})
                vals, why = data_volume(meta["role"], rec)
                for k, v in vals.items():
                    if row["metrics"].get(k) is None:  # first seed with a value, since seeds share the row
                        row["metrics"][k] = v
                    tok_cols.append(k)
                if why:
                    warnings.append(f"{m.id}/{label}: {meta['role']} data volume ({', '.join(k for k, v in vals.items() if v is None)}): {why}")
                continue
            if meta.get("role") == "pretrain":  # compute basis of BPE vs FANTA comparisons
                label = row_label(meta["tokenizer"], meta["seed"], meta.get("row", ""))
                row = rows.setdefault((m.id, label), {"row": label, "experiment": m.id, "tokenizer": meta["tokenizer"], "spec_hashes": set(), "metrics": {}})
                row["spec_hashes"].add(rec.get("spec_hash", ""))
                vals, why = parity_metrics(meta) if meta.get("config") else ({k: None for k in PARITY}, "run recorded before the driver stored its config path")
                for k, v in vals.items():
                    row["metrics"][f"{meta['model']}.{k}"] = v
                    model_cols.append(f"{meta['model']}.{k}")
                if why:
                    warnings.append(f"{m.id}/{label}: {meta['model']} compute basis ({', '.join(k for k, v in vals.items() if v is None)}): {why}")
                continue
            if meta.get("role") not in ("bpb", "lm"):
                continue
            label = row_label(meta["tokenizer"], meta["seed"], meta.get("row", ""))
            row = rows.setdefault((m.id, label), {"row": label, "experiment": m.id, "tokenizer": meta["tokenizer"], "spec_hashes": set(), "metrics": {}})
            row["spec_hashes"].add(rec.get("spec_hash", ""))
            row.setdefault("seed", meta["seed"])
            for tag, path in meta["files"].items():
                data = load_json(path)
                if data is None:
                    warnings.append(f"{m.id}/{label}: result file not readable yet: {path}")
                    continue
                for col, v in model_metrics(tag, data, tasks).items():
                    col = f"{meta['model']}.{col}"
                    row["metrics"][col] = v
                    model_cols.append(col)
                    if v is None:
                        warnings.append(f"{m.id}/{label}: {path} has no value for {col} (schema differs?)")
    for m, st in items:  # W&B run ids per row, from the driver's registry
        reg: dict[str, list[str]] = {}
        for r in wandb_registry.read_registry(wandb_wiring.registry_file(m)):
            reg.setdefault(r.get("job_name"), []).append(f"{r['project']}/{r['run_id']}")
        for name, rec in st.jobs.items():
            meta = rec.get("meta") or {}
            if meta.get("role") in ("tok_eval", "postharvest", "seg_train", "bpe_train", "harvest"):
                label = row_label(meta["candidate"], 0, "")
            elif meta.get("role") in ("pretrain", "bpb", "lm", "sib_enc"):
                label = row_label(meta["tokenizer"], meta["seed"], meta.get("row", ""))
            else:
                continue
            if (m.id, label) in rows:
                rows[(m.id, label)].setdefault("run_ids", []).extend(i for i in reg.get(name, []) if i not in rows[(m.id, label)].get("run_ids", []))
    # repeat tokenizer metrics on that tokenizer's model rows
    for (exp, _), row in rows.items():
        base = rows.get((exp, row_label(row["tokenizer"], 0, "")))
        if base and base is not row:
            row.setdefault("morph_mode", base.get("morph_mode", "-"))
            for k, v in base["metrics"].items():
                if "." not in k:
                    row["metrics"].setdefault(k, v)
    cols = list(dict.fromkeys(tok_cols)) + sorted(dict.fromkeys(model_cols))
    out_rows = []
    for (exp, label), row in sorted(rows.items()):
        out_rows.append({**row, "spec_hashes": sorted(h[:12] for h in row["spec_hashes"] if h), "wandb": links[exp]})
    rep = {"columns": cols, "rows": out_rows, "warnings": sorted(set(warnings)), "experiments": [{"id": m.id, "kind": m["kind"], "manifest_hash": m.hash,
           "spec_hash": st.data["spec_hash"]} for m, st in items], "links": links,
            "spec_cache": caches,
            "morph_scope": {k: {"scope": v["scope"], "in": sorted(v["in"]), "outside": sorted(v["out"]), "unmapped": sorted(v["unmapped"])} for k, v in scopes.items()}}
    from experiments.reports import vs_report

    vs = vs_report.build(items)  # empty unless a manifest enables vs_sweep
    if vs is not None:
        rep["vs_sweep"] = vs
    return rep


def render_markdown(rep: dict[str, Any]) -> str:
    cols = rep["columns"]
    lines = ["# Experiment report", ""]
    for e in rep["experiments"]:
        lines.append(f"- {e['id']} ({e['kind']}): manifest `{e['manifest_hash'][:12]}`, spec `{e['spec_hash'][:12]}`, W&B groups: " +
                     ", ".join(f"[{p}]({u})" for p, u in rep["links"][e["id"]].items()))
    for exp, line in rep.get("spec_cache", {}).items():
        lines += ["", f"Spec data cache of {exp}: {line}"]
    for exp, sc in rep.get("morph_scope", {}).items():
        short = lambda xs: ", ".join(xs[:12]) + (f", ... (+{len(xs) - 12})" if len(xs) > 12 else "") if xs else "none"  # noqa: E731
        lines += ["", f"Headline morphology of {exp} (morph_f1, morphscore): macro over the gold languages that are TRAINING languages of tokenizer_train_text "
                      f"[{sc['scope']}]: {len(sc['in'])} language(s) in scope ({short(sc['in'])}). Excluded as outside the training languages "
                      f"({len(sc['outside'])}): {short(sc['outside'])} (reported separately as morph_f1_outside_mix / morphscore_outside_mix; morph_f1_all / morphscore_all = every gold language). "
                      f"Gold keys without a canonical language ({len(sc['unmapped'])}), excluded from both groups: {short(sc['unmapped'])}."]
    head = ["row", "experiment", "spec", "morph_mode", *cols]
    lines += ["", "| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rep["rows"]:
        cells = [r["row"], r["experiment"], ",".join(r["spec_hashes"]) or "-", r.get("morph_mode", "-")] + [formatting.fmt(r["metrics"].get(c)) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    with_ids = [r for r in rep["rows"] if r.get("run_ids")]
    if with_ids:
        lines += ["", "## W&B run ids (project/id)", ""] + [f"- {r['row']} ({r['experiment']}): {', '.join(r['run_ids'])}" for r in with_ids]
    if rep["warnings"]:
        lines += ["", "## Missing or unreadable", ""] + [f"- {w}" for w in rep["warnings"]]
    if rep.get("vs_sweep"):
        from experiments.reports import vs_report

        lines.append(vs_report.render_markdown(rep["vs_sweep"]))
    return "\n".join(lines) + "\n"
