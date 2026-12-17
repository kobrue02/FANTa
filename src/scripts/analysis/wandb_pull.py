"""Compact one-line-per-run status of W&B runs, with a snapshot to detect stalls and changes."""

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from common.wandb_utils import registry as wandb_registry

ENTITY = wandb_registry.DEFAULT_ENTITY
DEFAULT_PROJECTS = ("fanta", "bpe", "pretraining", "parity_bpe", "superbpe", "manta", "analysis")
HEADLINE = ("train/loss", "loss", "train/ce_loss", "val_loss", "eval/val_loss", "eval/gini", "eval/avg_compression", "eval/med_mean",
            "eval/morph_heldout/consistency_f1_mean", "perf/tok_s", "train/token_loss")
FAILED_STATES = ("failed", "crashed", "killed")
TOTAL_KEYS = ("total_steps", "train/total_steps", "steps", "max_steps")

WANDB_ENTITY = os.environ.get("WANDB_ENTITY") or ENTITY
STALL_MINUTES = 20.0
RETRIES = 3


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _fmt(v: float) -> str:
    return f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3g}"


def fetch(api: Any, spec: Mapping[str, Any], retries: int = 3, sleep: float = 2.0, keys: tuple[str, ...] = ()) -> dict[str, Any]:
    """One run's state, summary and config with bounded retries; returns {'error': ...} instead of raising."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            run = api.run(spec["path"])
            summary = dict(getattr(run.summary, "_json_dict", None) or dict(run.summary))
            cfg = dict(run.config or {})
            total = next((_num(cfg.get(k)) for k in TOTAL_KEYS if _num(cfg.get(k))), None) or _num((cfg.get("train") or {}).get("steps"))
            out = {"state": run.state, "name": run.name, "summary": summary, "total": total, "id": run.id, "url": getattr(run, "url", None)}
            for key in keys:  # history fallback for a key missing from the summary
                if key not in summary:
                    rows = list(run.scan_history(keys=[key]))
                    if rows:
                        summary[key] = rows[-1][key]
            return out
        except Exception as e:  # noqa: BLE001  timeouts/429/404 must not abort the other runs
            last = e
            time.sleep(sleep * (attempt + 1) if attempt + 1 < retries else 0)
    return {"error": f"{type(last).__name__}: {last}"}


def digest(info: Mapping[str, Any]) -> dict[str, Any]:
    s = info.get("summary") or {}
    finals = {k: v for k, v in s.items() if k.startswith("final/") and _num(v) is not None}
    return {"state": info.get("state"), "step": s.get("_step"), "finals": finals}


def status_line(spec: Mapping[str, Any], info: Mapping[str, Any], prev: Mapping[str, Any] | None, now: float, stall_min: float) -> tuple[str, list[str]]:
    """Return (one-line summary, flags); flags are FAIL, NAN, STALL, ERR and NEW."""
    name = spec.get("name") or info.get("name") or spec["path"]
    if "error" in info:
        return f"{name} | ERR {info['error'][:80]}", ["ERR"]
    s, state = info["summary"], str(info["state"])
    step, total, flags = _num(s.get("_step")), info.get("total"), []
    pos = "-" if step is None else f"{int(step)}" + (f"/{int(total)} ({100 * step / total:.0f}%)" if total else "")
    eta = _num(s.get("perf/eta_hours"))
    parts = [name, state, pos, f"eta {eta:.1f}h" if eta is not None and state == "running" else "-"]
    shown = [k for k in s if k.startswith("final/") and _num(s[k]) is not None][:8] or [k for k in HEADLINE if _num(s.get(k)) is not None][:5]
    parts.append(" ".join(f"{k.split('/', 1)[-1] if k.startswith('final/') else k}={_fmt(s[k])}" for k in shown) or "-")
    if state in FAILED_STATES:
        flags.append("FAIL")
    if (_num(s.get("anomaly/nan_steps")) or 0) > 0 or any(isinstance(v, float) and not math.isfinite(v) for v in s.values()):
        flags.append("NAN")
    ts = _num(s.get("_timestamp"))
    age_min = (now - ts) / 60 if ts else None
    changed_at = (prev or {}).get("step_changed_at", now)
    if prev and prev.get("step") != step:
        changed_at = now
    if state == "running" and ((prev and prev.get("step") == step and (now - changed_at) / 60 > stall_min) or (age_min is not None and age_min > stall_min)):
        flags.append("STALL")
        parts.append(f"no new step for {max((now - changed_at) / 60, age_min or 0):.0f} min")
    if prev is None:
        flags.append("NEW")
    return " | ".join(parts) + (" | !" + ",".join(f for f in flags if f != "NEW") if any(f != "NEW" for f in flags) else ""), flags


def collect_specs(args: argparse.Namespace, api: Any) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if args.registry:
        for rec in wandb_registry.read_registry(args.registry):
            specs.append({"path": wandb_registry.run_path(rec), "name": rec.get("name"), "project": rec["project"], "run_id": rec["run_id"]})
    for item in [i for i in (args.ids or "").split(",") if i]:
        bits = item.split("/")
        proj, rid = (args.project, bits[0]) if len(bits) == 1 else (bits[-2], bits[-1])
        specs.append({"path": f"{bits[0] if len(bits) == 3 else WANDB_ENTITY}/{proj}/{rid}", "name": None, "project": proj, "run_id": rid})
    if args.group:
        for proj in ([args.project] if args.project else DEFAULT_PROJECTS):
            try:
                for r in api.runs(f"{WANDB_ENTITY}/{proj}", filters={"group": args.group}):
                    specs.append({"path": "/".join(r.path), "name": r.name, "project": proj, "run_id": r.id})
            except Exception as e:  # noqa: BLE001  unknown project in the entity
                print(f"# project {proj}: {type(e).__name__}", file=sys.stderr)
    seen: set[str] = set()
    return [s for s in specs if not (s["path"] in seen or seen.add(s["path"]))]


def pull(specs: list[dict[str, Any]], api: Any, snapshot: Mapping[str, Any] | None = None, *, stall_min: float = 20.0, now: float | None = None,
         keys: tuple[str, ...] = (), retries: int = 3, sleep: float = 2.0) -> dict[str, Any]:
    """Return {'header', 'lines', 'snapshot'} for the run specs against a previous snapshot."""
    now = time.time() if now is None else now
    snapshot = snapshot or {}
    lines, new_snap, counts = [], {}, {"running": 0, "finished": 0, "failed": 0, "other": 0}
    stalled = 0
    for spec in specs:
        info = fetch(api, spec, retries, sleep, keys)
        prev = snapshot.get(spec["path"])
        line, flags = status_line(spec, info, prev, now, stall_min)
        if "error" in info:
            new_snap[spec["path"]] = prev or {}
            counts["other"] += 1
        else:
            d = digest(info)
            new_snap[spec["path"]] = {**d, "step_changed_at": now if (prev is None or prev.get("step") != d["step"]) else prev.get("step_changed_at", now)}
            state = str(info["state"])
            counts["failed" if state in FAILED_STATES else state if state in counts else "other"] += 1
        stalled += "STALL" in flags
        changed = prev is None or (digest(info) != {k: prev.get(k) for k in ("state", "step", "finals")} if "error" not in info else True) or bool(set(flags) - {"NEW"})
        lines.append({"path": spec["path"], "line": line, "flags": flags, "changed": changed, "name": spec.get("name") or info.get("name")})
    header = (f"# {len(specs)} runs: {counts['running']} running, {counts['finished']} finished, {counts['failed']} failed, {counts['other']} other"
              f" | stalled {stalled} | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')}")
    return {"header": header, "lines": lines, "snapshot": new_snap}


def main(argv: list[str] | None = None, api: Any = None) -> int:
    p = argparse.ArgumentParser(description="Print a compact status line per W&B run.")
    p.add_argument("--registry")
    p.add_argument("--ids", help="Comma-separated [entity/]project/run_id.")
    p.add_argument("--group")
    p.add_argument("--project")
    p.add_argument("--snapshot", help="JSON of the previous pull, used for stall and change detection.")
    p.add_argument("--changes-only", action="store_true")
    p.add_argument("--key", action="append", default=[], help="Repeatable history fallback for a key missing from the summary.")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if not (args.registry or args.ids or args.group):
        p.error("give --registry, --ids or --group")
    api = api or __import__("wandb").Api(timeout=30)
    snap: dict[str, Any] = {}
    if args.snapshot and os.path.exists(args.snapshot):
        try:
            snap = json.load(open(args.snapshot))
        except ValueError:
            snap = {}
    result = pull(collect_specs(args, api), api, snap, stall_min=STALL_MINUTES, keys=tuple(args.key), retries=RETRIES)
    if args.snapshot:
        os.makedirs(os.path.dirname(os.path.abspath(args.snapshot)), exist_ok=True)
        json.dump(result["snapshot"], open(args.snapshot, "w"), indent=1)
    shown = [r for r in result["lines"] if r["changed"] or not args.changes_only]
    if args.json:
        print(json.dumps({"header": result["header"], "runs": shown}, indent=1))
    else:
        print(result["header"])
        for r in shown:
            print(r["line"])
        if args.changes_only and len(shown) < len(result["lines"]):
            print(f"# {len(result['lines']) - len(shown)} unchanged run(s) omitted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
