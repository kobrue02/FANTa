"""Run-id registry with one JSON line per W&B run in output/experiments/<exp>/wandb_runs.jsonl."""

import json
import os
from collections.abc import Iterable, Mapping
from typing import Any

try:
    import fcntl
except ImportError:  # Non-POSIX: appends stay single write() calls, which is enough locally.
    fcntl = None  # type: ignore[assignment]

FIELDS = ("exp_id", "job_name", "project", "run_id", "name", "group", "url", "state", "entity")
DEFAULT_ENTITY = "konradbrg-uni"


def registry_path(exp_id: str, root: str = "output/experiments") -> str:
    return os.path.join(root, exp_id, "wandb_runs.jsonl")


def register(exp_id: str, job_name: str, project: str, run_id: str, name: str, group: str | None = None, url: str | None = None,
             path: str | None = None, entity: str | None = None, **extra: Any) -> str:
    """Append one locked record and return the file written, without raising on a read-only filesystem."""
    path = path or os.environ.get("EXPERIMENT_REGISTRY") or registry_path(exp_id)
    rec = {"exp_id": exp_id, "job_name": job_name, "project": project, "run_id": run_id, "name": name, "group": group, "url": url,
           "entity": entity or os.environ.get("WANDB_ENTITY") or DEFAULT_ENTITY, **extra}
    line = json.dumps(rec, sort_keys=True) + "\n"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a") as f:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()
            finally:
                if fcntl:
                    fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        pass
    return path


def read_registry(path: str, dedupe: bool = True) -> list[dict[str, Any]]:
    """Read records in file order; with dedupe the last one per run wins and earlier ones fill gaps."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for raw in f:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(rec, dict) or not rec.get("run_id"):
                continue
            if not dedupe:
                rows.append(rec)
                continue
            key = (str(rec.get("project")), str(rec["run_id"]))
            out[key] = {**{k: v for k, v in out.get(key, {}).items() if v is not None}, **{k: v for k, v in rec.items() if v is not None}}
    return rows if not dedupe else list(out.values())


def run_path(rec: Mapping[str, Any]) -> str:
    """Return `entity/project/run_id` as `wandb.Api().run()` expects it."""
    return f"{rec.get('entity') or DEFAULT_ENTITY}/{rec['project']}/{rec['run_id']}"


def paste_block(registry: Iterable[Mapping[str, Any]], states: Mapping[str, str] | None = None) -> str:
    """Render the runs as a plain-text table followed by an ids line for --ids."""
    recs = list(registry)
    states = states or {}
    rows = [(r.get("name") or r.get("job_name") or "-", str(r.get("project")), str(r["run_id"]), states.get(str(r["run_id"])) or r.get("state") or "-",
             r.get("url") or "-") for r in recs]
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(("name", "project", "run_id", "state", "url"))]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format("name", "project", "run_id", "state", "url").rstrip(), "-+-".join("-" * w for w in widths)]
    lines += [fmt.format(*r).rstrip() for r in rows]
    lines.append("ids: " + ",".join(f"{r.get('project')}/{r['run_id']}" for r in recs))
    return "\n".join(lines)
