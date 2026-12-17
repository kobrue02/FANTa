"""Read-only probes of code and machine for run provenance that return None or "unknown" instead of raising."""

import hashlib
import importlib.metadata
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

_LIBS = ("torch", "numpy", "datasets", "transformers", "tokenizers", "huggingface_hub", "wandb", "pyyaml", "langcodes", "pyarrow")
_SLURM_KEYS = {
    "job_id": "SLURM_JOB_ID", "array_job_id": "SLURM_ARRAY_JOB_ID", "array_task_id": "SLURM_ARRAY_TASK_ID",
    "job_name": "SLURM_JOB_NAME", "partition": "SLURM_JOB_PARTITION", "nodelist": "SLURM_JOB_NODELIST",
    "num_nodes": "SLURM_JOB_NUM_NODES", "cpus_per_task": "SLURM_CPUS_PER_TASK", "gpus": "SLURM_GPUS_ON_NODE",
    "submit_dir": "SLURM_SUBMIT_DIR", "restart_count": "SLURM_RESTART_COUNT",
}
PROVENANCE_SUFFIX = ".provenance.json"
_sha_cache: dict[tuple[str, int, int], str] = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(args: list[str], cwd: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_info(cwd: str | None = None) -> dict[str, Any]:
    """Return commit, branch, dirty and untracked, letting GIT_COMMIT/GIT_DIRTY override for checkouts without .git."""
    cwd = cwd or os.path.dirname(os.path.abspath(__file__))
    commit = os.environ.get("GIT_COMMIT") or _git(["rev-parse", "HEAD"], cwd)
    status = _git(["status", "--porcelain"], cwd)
    lines = status.splitlines() if status else []
    dirty_env = os.environ.get("GIT_DIRTY")
    return {
        "commit": commit,
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd),
        "dirty": (dirty_env == "1") if dirty_env is not None else (None if status is None else any(not ln.startswith("??") for ln in lines)),
        "untracked": None if status is None else sum(ln.startswith("??") for ln in lines),
    }


def slurm_info() -> dict[str, str]:
    """Return the SLURM_* variables of this job, empty outside SLURM."""
    return {k: os.environ[v] for k, v in _SLURM_KEYS.items() if v in os.environ}


def library_versions(names: tuple[str, ...] = _LIBS) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def runtime_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(), "pid": os.getpid(), "python": sys.version.split()[0], "platform": platform.platform(),
        "cwd": os.getcwd(), "timestamp": utc_now(), "libraries": library_versions(),
    }


def hardware_info() -> dict[str, Any]:
    """Return CPU count and CUDA devices, consulting torch only if it is already imported."""
    info: dict[str, Any] = {"cpu_count": os.cpu_count()}
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            n = torch.cuda.device_count()
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(n)]
        except Exception:  # noqa: BLE001  a broken CUDA install must not break origin information
            info["gpus"] = None
    return info


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    """Return the streaming sha256 of a file, cached per (path, size, mtime)."""
    path = os.path.abspath(path)
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _sha_cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(chunk), b""):
                h.update(block)
        _sha_cache[key] = h.hexdigest()
    return _sha_cache[key]


def file_identity(path: str | None) -> dict[str, Any] | None:
    """Return path, sha256 and size of a file, a missing marker if absent, or None for no path."""
    if not path:
        return None
    if not os.path.exists(path):
        return {"path": path, "missing": True}
    return {"path": path, "sha256": file_sha256(path), "size_bytes": os.path.getsize(path)}
