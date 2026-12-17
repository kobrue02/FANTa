"""Classifies the state's jobs from sacct, squeue and output files."""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from experiments.state import ACTIVE, State

ACTIVE_STATES = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED", "RESIZING", "SUSPENDED", "SIGNALING", "STAGE_OUT"}
LOST_GRACE_MIN = 30.0  # minutes a job may be unknown to squeue and sacct before it counts as lost
FAILED_STATES = {"FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
SACCT_FORMAT = "JobID,JobName,State,ExitCode,Elapsed"


@dataclass(frozen=True)
class Row:
    job_id: str
    name: str
    state: str
    exit_code: str = ""
    elapsed: str = ""


def norm_state(s: str) -> str:
    return s.strip().split()[0].rstrip("+").upper() if s.strip() else ""


def parse_sacct(text: str) -> list[Row]:
    """Parses `sacct -n -P -X --format=JobID,JobName,State,ExitCode,Elapsed` output."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 3 and re.match(r"\d", parts[0]) and "." not in parts[0]:  # skip job steps such as 123.batch
            rows.append(Row(parts[0].split(".")[0], parts[1], norm_state(parts[2]), parts[3] if len(parts) > 3 else "", parts[4] if len(parts) > 4 else ""))
    return rows


def parse_squeue(text: str) -> list[Row]:
    """Parses `squeue -h -o '%i|%j|%T'` output."""
    return [Row(p[0], p[1], norm_state(p[2])) for p in (ln.strip().split("|") for ln in text.splitlines()) if len(p) >= 3 and re.match(r"\d", p[0])]


def sacct_command(since: str) -> list[str]:
    return ["sacct", "-n", "-P", "-X", "--starttime", since, f"--format={SACCT_FORMAT}"]


def squeue_command() -> list[str]:
    return ["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T"]


class View:
    """All queue rows known to the driver, indexed by id and name."""

    def __init__(self, rows: list[Row]):
        """Keeps one row per job id; the later (live squeue) row wins."""
        by_id: dict[str, Row] = {}
        for r in rows:
            by_id[r.job_id] = r
        self.rows = list(by_id.values())

    def by_id(self, job_id: str) -> list[Row]:
        return [r for r in self.rows if r.job_id == job_id]

    def by_name(self, name: str) -> list[Row]:
        return [r for r in self.rows if r.name == name]

    @classmethod
    def from_text(cls, sacct: str = "", squeue: str = "") -> "View":
        return cls(parse_sacct(sacct) + parse_squeue(squeue))

    @classmethod
    def from_cluster(cls, since: str, run: Callable[[list[str]], str] | None = None) -> "View | None":
        """Runs sacct and squeue; None if they are not available here."""
        if run is None:
            if not shutil.which("sacct"):
                return None
            def run(argv: list[str]) -> str:
                return subprocess.run(argv, capture_output=True, text=True).stdout
        return cls.from_text(run(sacct_command(since)), run(squeue_command()))


def classify(rec: dict[str, Any], view: View | None, lost_grace_min: float = LOST_GRACE_MIN, now: datetime | None = None) -> tuple[str, str]:
    """Returns (status, detail) of one state record."""
    if rec.get("mode") == "local":
        return ("done", "") if rec.get("returncode") == 0 else (("failed", f"exit code {rec.get('returncode')}") if "returncode" in rec else (rec["status"], ""))
    outputs = rec.get("outputs") or []
    if outputs and all(os.path.exists(o) for o in outputs):
        return "done", ""
    if view is None:
        return rec["status"], "queue not queried"
    rows = _rows(rec, view)
    active = [r for r in rows if r.state in ACTIVE_STATES]
    if active:
        return ("running" if any(r.state == "RUNNING" for r in active) else "submitted"), ",".join(f"{r.job_id}:{r.state}" for r in active)
    main = [r for r in rows if not r.name.endswith(".wait")]
    latest = max(main, key=lambda r: _id_key(r.job_id)) if main else None  # earlier attempts with the same name are never decisive
    history = [r for r in main if r is not latest and r.state in FAILED_STATES]
    note = f" (earlier attempt(s) not counted: {', '.join(f'{r.job_id} {r.state}' for r in history)})" if history else ""
    bad = [latest] if latest is not None and latest.state in FAILED_STATES else ([] if main else [r for r in rows if r.state in FAILED_STATES])
    if bad:
        last = bad[-1]
        if last.name.endswith(".wait") and last.state in ("TIMEOUT", "CANCELLED"):
            return "failed", (f"WAITER {last.state} (job {last.job_id}): this only means the wait_for_files poller stopped; the job it waits for did NOT fail "
                              "(a waiter normally resubmits itself; fix the cause or --retry-failed resubmits the waiter)")
        return "failed", f"{last.state} (exit {last.exit_code or '?'}) job {last.job_id}" + note
    if latest is not None and latest.state == "COMPLETED":
        if not outputs:
            return "done", f"COMPLETED job {latest.job_id} (no output files declared)" + note
        missing = [o for o in outputs if not os.path.exists(o)]
        return "failed", f"job {latest.job_id} COMPLETED but outputs are missing: {missing[:3]}" + (" (a resubmitting wrapper exited 0 without a successor in the queue)" if rec.get("resubmits") else "")
    lost = _lost(rec, rows, lost_grace_min, now)
    if lost:
        return "failed", lost
    return rec["status"], "no queue record (outside the sacct window?)"


def _rows(rec: dict[str, Any], view: View) -> list[Row]:
    name = rec.get("slurm_name", "")
    return list({r.job_id: r for r in view.by_id(str(rec.get("id"))) + view.by_name(name) + view.by_name(name + ".wait")}.values())


def queued_jobs(state: State, names: list[str], view: View | None) -> set[str]:
    """Returns which `names` are PENDING or RUNNING; raises without a queue view."""
    if view is None:
        raise ValueError("cannot query the queue here (no sacct/squeue): run on the cluster login node, or pass --sacct-file/--squeue-file")
    return {n for n in names if n in state.jobs and any(r.state in ACTIVE_STATES for r in _rows(state.jobs[n], view))}


def _lost(rec: dict[str, Any], rows: list[Row], grace_min: float, now: datetime | None) -> str:
    """True if a job without outputs is unknown to squeue and sacct for over `grace_min` minutes."""
    if rows or rec.get("status") not in ("submitted", "running") or not rec.get("submitted_at"):
        return ""
    try:
        age = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(str(rec["submitted_at"]))).total_seconds() / 60
    except ValueError:
        return ""
    if age <= grace_min:
        return ""
    return f"lost: no queue/sacct record for id {rec.get('id')} {age:.0f} min after submission and its outputs are missing (cancelled while pending?); --retry-failed resubmits it"


def _id_key(job_id: str) -> tuple[int, str]:
    head = job_id.split("_")[0].split(".")[0]
    return (int(head) if head.isdigit() else -1, job_id)


def log_hint(m_logs: str, rec: dict[str, Any], view: View | None) -> str:
    name = rec.get("slurm_name", "")
    ids = sorted({r.job_id for r in (view.by_name(name) if view else [])} | ({str(rec["id"])} if rec.get("id") else set()))
    return ", ".join(f"{m_logs}/{name}_{i}.out" for i in ids) or f"{m_logs}/{name}_<jobid>.out"


def refresh(state: State, view: View | None, retry_failed: bool = False, lost_grace_min: float = LOST_GRACE_MIN) -> dict[str, tuple[str, str]]:
    """Reclassifies all submitted jobs, persists changes and returns them."""
    out: dict[str, tuple[str, str]] = {}
    for name, rec in state.jobs.items():
        if rec.get("status") in ("planned", "blocked", "superseded") or rec.get("resolved") or (rec.get("status") == "failed" and not rec.get("id")):
            continue
        status, detail = classify(rec, view, lost_grace_min)
        if status == "submitted" and rec["status"] == "running":
            status = "running"
        if rec["status"] == "failed" and status not in ("done",):
            status = "failed"  # a failed job stays failed until explicitly retried
        if status != rec["status"] or detail != rec.get("detail", ""):
            rec["status"], rec["detail"] = status, detail
        out[name] = (status, detail)
    state.save()
    return out


def stage_status(state: State, stage: str) -> str:
    recs = [r for r in state.jobs.values() if r.get("stage") == stage and r.get("status") != "superseded"]
    if not recs:
        return "planned"
    if any(r["status"] == "failed" for r in recs):
        return "failed"
    if all(r["status"] == "done" for r in recs):
        return "done"
    return "running" if any(r["status"] in ACTIVE or r["status"] == "done" for r in recs) else "planned"


def render_status(state: State, logs_root: str, view: View | None) -> str:
    lines = [f"experiment {state.data['experiment_id']} ({state.data['kind']}) manifest {state.data['manifest_hash'][:12]} spec {state.data['spec_hash'][:12]}", ""]
    stages = sorted({r["stage"] for r in state.jobs.values()}, key=lambda s: s)
    for st in stages:
        lines.append(f"stage {st}: {stage_status(state, st)}")
        for name, rec in sorted(state.jobs.items()):
            if rec["stage"] != st:
                continue
            extra = f"  [{rec.get('detail')}]" if rec.get("detail") else ""
            lines.append(f"  {rec['status']:9s} {name}  id={rec.get('id', '-')}{extra}")
            if rec["status"] == "failed":
                lines.append(f"            log: {log_hint(logs_root, rec, view)}")
    reg = state.data.get("wandb_registry")
    if reg:
        lines += ["", f"W&B run registry: {reg}  (python -m experiments runs --manifest <manifest> --format paste)"]
    if view is None:
        lines += ["", "queue not queried (no sacct here). Run on the cluster, or paste:", "  sacct -n -P -X --starttime <date> --format=" + SACCT_FORMAT + " > sacct.txt",
                  "  squeue -h -u $USER -o '%i|%j|%T' > squeue.txt", "and pass --sacct-file sacct.txt --squeue-file squeue.txt"]
    return "\n".join(lines)
