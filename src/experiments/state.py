"""Rerun-safe state file of jobs, gate decisions and sweep path."""

import fcntl
import json
import os
import time
from contextlib import contextmanager
from typing import Any, Iterator

from common.utils import run_info
from common.utils import atomic_io
from experiments.config.manifest import Manifest
from experiments.config.wandb_wiring import registry_file

STATUSES = ("planned", "submitted", "running", "done", "failed", "blocked", "superseded")
ACTIVE = ("submitted", "running")


class StateError(RuntimeError):
    """The state file does not belong to this manifest."""


def state_path(m: Manifest) -> str:
    return os.path.join(m.path_of("state_root"), "state.json")


class StateLocked(RuntimeError):
    """Another driver process holds the state lock."""


class State:
    def __init__(self, path: str, data: dict[str, Any]):
        self.path, self.data = path, data
        self._depth = 0

    @contextmanager
    def locked(self, timeout: float = 120.0) -> Iterator["State"]:
        """Locks the state for read-modify-write: re-reads on entry, saves on exit.

        Re-entrant within a process; raises StateLocked after `timeout` seconds.
        """
        if self._depth:
            self._depth += 1
            try:
                yield self
            finally:
                self._depth -= 1
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        fd = os.open(self.path + ".lock", os.O_CREAT | os.O_RDWR)
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise StateLocked(f"{self.path}.lock is held by another driver process (waited {timeout:.0f}s)") from None
                    time.sleep(min(0.2, max(0.01, timeout / 10)))
            if os.path.exists(self.path):
                with open(self.path) as f:
                    self.data = json.load(f)
            self._depth = 1
            try:
                yield self
            finally:
                self._depth = 0
                self.save()
        finally:
            os.close(fd)

    @classmethod
    def open(cls, m: Manifest, spec_hash: str, spec_path: str, accept_manifest_change: bool = False, git: str | None = None) -> "State":
        """Loads or creates the state; refuses another kind or id, or a changed manifest.

        Args:
            accept_manifest_change: accept a new manifest hash, keeping the old one in `manifest_history`.
        """
        path = state_path(m)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            if data.get("kind") != m["kind"] or data.get("experiment_id") != m.id:
                raise StateError(f"{path} belongs to {data.get('kind')} experiment {data.get('experiment_id')!r}, not {m['kind']} {m.id!r}: refusing to mix smoke and real")
            if data["manifest_hash"] != m.hash:
                if not accept_manifest_change:
                    raise StateError(f"the manifest changed since {path} was created (hash {data['manifest_hash'][:12]} -> {m.hash[:12]}); "
                                     "re-run with --accept-manifest-change to continue under the new manifest (finished jobs are kept)")
                data.setdefault("wandb_registry", registry_file(m))
                st = cls(path, data)
                with st.locked():  # persist now: locked() re-reads the file and would drop an in-memory change
                    if st.data["manifest_hash"] != m.hash:
                        st.data.setdefault("manifest_history", []).append({"hash": st.data["manifest_hash"], "until": run_info.utc_now()})
                        st.data["manifest_hash"] = m.hash
                return st
            data.setdefault("wandb_registry", registry_file(m))
            st = cls(path, data)
        else:
            data = {"wandb_registry": registry_file(m), "experiment_id": m.id, "kind": m["kind"], "manifest": m.path, "manifest_hash": m.hash, "spec": spec_path, "spec_hash": spec_hash,
                    "wandb_group": m.id, "created": run_info.utc_now(), "git_commit": git if git is not None else run_info.git_info()["commit"],
                    "decisions": {}, "jobs": {}, "stages": {}}
            st = cls(path, data)
        return st

    @classmethod
    def read(cls, m: Manifest) -> "State":
        """Opens an existing state without checking the hash."""
        path = state_path(m)
        if not os.path.exists(path):
            raise StateError(f"no state file {path}: nothing has been run for {m.id} yet")
        with open(path) as f:
            data = json.load(f)
        if data.get("kind") != m["kind"] or data.get("experiment_id") != m.id:
            raise StateError(f"{path} belongs to {data.get('kind')} experiment {data.get('experiment_id')!r}, not {m['kind']} {m.id!r}: refusing to mix smoke and real")
        return cls(path, data)

    @property
    def decisions(self) -> dict[str, Any]:
        return self.data["decisions"]

    @property
    def jobs(self) -> dict[str, dict[str, Any]]:
        return self.data["jobs"]

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        atomic_io.write_json(self.path, self.data, indent=1, sort_keys=True, default=str)

    def record_job(self, name: str, **fields: Any) -> dict[str, Any]:
        rec = self.jobs.setdefault(name, {})
        rec.update(fields)
        self.save()
        return rec

    def decide(self, gate: str, decision: dict[str, Any]) -> None:
        self.decisions[gate] = decision
        self.save()

    def resolve(self, jobs: list[str], reason: str, who: str, as_status: str = "done", queued: set[str] | None = None) -> list[str]:
        """Marks jobs done or failed with an audit record and returns the changed names.

        Refuses unknown and still queued jobs.
        """
        changed: list[str] = []
        with self.locked():
            for name in jobs:
                rec = self.jobs.get(name)
                if rec is None:
                    raise StateError(f"unknown job {name!r}; known jobs: {', '.join(sorted(self.jobs)[:8])} ...")
                if rec.get("status") in ("planned", "blocked", "superseded") or name in (queued or set()):
                    raise StateError(f"job {name} is {rec.get('status')}{' and in the queue' if name in (queued or set()) else ''}: only failed, done or lost jobs can be resolved")
                if rec.get("status") in ("submitted", "running") and queued is None:
                    raise StateError(f"job {name} is {rec.get('status')} in the state: the queue must show it is not pending/running (pass the queue view)")
            for name in jobs:
                rec = self.jobs[name]
                entry = {"at": run_info.utc_now(), "by": who, "reason": reason, "from_status": rec["status"], "from_detail": rec.get("detail", ""), "job_id": rec.get("id")}
                rec.setdefault("resolutions", []).append(entry)
                rec.update(status=as_status, detail=f"resolved {as_status} by {who}: {reason}")
                if as_status == "done":
                    rec["resolved"] = True  # sticky: refresh never reclassifies a resolved job
                else:
                    rec.pop("resolved", None)
                self.data.setdefault("audit", []).append({**entry, "job": name, "action": f"resolve {as_status}"})
                changed.append(name)
        return changed
