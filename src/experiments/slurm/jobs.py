"""Job records of the DAG, their sbatch command lines and helper scripts."""

import os
import shlex
from dataclasses import dataclass, field
from typing import Any

from experiments.config.manifest import Manifest
from experiments.config.wandb_wiring import RunSpec, job_wandb_env

RUN_SH = "jobs/experiments/run.sh"
WAIT_SH = "jobs/experiments/wait_for_files.sh"
MODES = ("sbatch", "waiter_sbatch", "waiter_run", "local")


@dataclass
class Wait:
    """What a waiter job polls for."""

    files: list[str] = field(default_factory=list)
    dirs_json: str = ""
    dirs_file: str = ""
    idle_dir: str = ""
    alive_names: list[str] = field(default_factory=list)  # SLURM job names whose presence proves the awaited work is alive

    def empty(self) -> bool:
        return not (self.files or self.dirs_json)


@dataclass
class Job:
    """One node of the job graph."""

    name: str
    stage: str
    jtype: str
    commands: list[list[str]]
    outputs: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    wait: Wait = field(default_factory=Wait)
    wrapper: str = ""  # resubmitting sbatch wrapper; empty runs `commands` through run.sh
    idle_dir: str = ""  # newest file here proves a resubmitting run is alive
    mode: str = "sbatch"
    deps: list[tuple[str, str]] = field(default_factory=list)  # (job name, afterok|afterany)
    env: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)  # report and gate roles, e.g. "role", "candidate", "row"
    needs: list[str] = field(default_factory=list)  # earlier stages whose outputs this job reads
    projected: bool = False  # built from an undecided gate (dry-run only)
    note: str = ""
    runs: list[RunSpec] = field(default_factory=list)  # one per wandb-logging command
    factors: dict[str, Any] = field(default_factory=dict)  # EXPERIMENT_FACTORS
    role: str = ""  # control | treatment | reference
    control: str = ""  # EXPERIMENT_CONTROL_OF
    question: str = ""  # EXPERIMENT_QUESTION
    files: list[str] = field(default_factory=list)  # generated configs attached to the run
    group: str = ""  # W&B group override
    eval_variant: str = ""  # zero_shot | inlang for single-variant SIB jobs
    needs_files: list[str] = field(default_factory=list)  # must exist before submission
    cmd_env: dict[int, dict[str, str]] = field(default_factory=dict)  # per-command env, script only

    def slurm_name(self, m: Manifest) -> str:
        return f"{m.id}.{self.name}"


def sbatch_options(m: Manifest, job: Job, jtype: str | None = None, name: str | None = None) -> list[str]:
    """Returns the sbatch resource options of a job."""
    r = m.resources(jtype or job.jtype)
    name = name or job.slurm_name(m)
    logs = m.path_of("logs_root")
    opts = [f"--job-name={name}", f"--partition={r['partition']}", f"--cpus-per-task={r['cpus']}", f"--time={r['time']}",
            f"--output={logs}/%x_%j.out", f"--error={logs}/%x_%j.err", "--kill-on-invalid-dep=yes", f"--mail-type={m['slurm']['mail_type']}"]
    # run.sh requests a GPU; without this override cpu_il rejects CPU jobs
    opts.append(f"--gres=gpu:{r['gpus']}" if r["gpus"] else "--gres=none")
    if r["mem"]:
        opts.append(f"--mem={r['mem']}")
    return opts


def export_option(env: dict[str, str]) -> str:
    """--export=ALL,K=V,... (values must not contain commas, slurm splits on them)."""
    for k, v in env.items():
        if "," in v:
            raise ValueError(f"env {k} contains a comma, which sbatch --export cannot carry: {v!r}")
    return "--export=ALL," + ",".join(f"{k}={v}" for k, v in sorted(env.items()))


def job_env(m: Manifest, job: Job, spec_hash: str) -> dict[str, str]:
    """Returns the environment of a job.

    SBATCH_JOB_NAME is its unique name, so resubmitted segments still match in status.
    """
    b = m.env.get("B", "")
    env = {"EXPERIMENT_ID": m.id, "EXPERIMENT_MANIFEST_HASH": m.hash[:16], "EXPERIMENT_STAGE": job.stage, "EXPERIMENT_JOB": job.name,
           "EXPERIMENT_SPEC_HASH": spec_hash[:16], "SBATCH_JOB_NAME": job.slurm_name(m), **job_wandb_env(m, job, spec_hash)}
    if b:
        env["B"] = b
        env["FINEWEB_EDU_LOCAL_DIR"] = m.env.get("FINEWEB_EDU_LOCAL_DIR") or f"{b}/data/fineweb_edu_local"
    if m.env.get("PROJECT_ROOT"):
        env["PROJECT_ROOT"] = m.env["PROJECT_ROOT"]
    if not job.wrapper and job.mode != "local" and "EXPERIMENT_FILES" in env:  # attach the job script to the run
        env["EXPERIMENT_FILES"] = ";".join([os.path.abspath(script_path(m, job)), env["EXPERIMENT_FILES"]])
    env.update(job.env)
    return env


PARENT_FLAGS = ("--output-dir", "--vocab-out", "--vocab-stats-out", "--save-token-freq", "--out-sh", "--json-out", "--output", "--out-root", "--root")


def output_dirs(job: Job) -> list[str]:
    """Returns the parent directories of all outputs, which some jobs do not create themselves."""
    dirs = {os.path.dirname(o) for o in job.outputs}
    for c in job.commands:
        for flag, value in zip(c, c[1:]):
            if flag in PARENT_FLAGS and value:
                dirs.add(os.path.dirname(value))
    return sorted(d for d in dirs if d)


def script_text(job: Job) -> str:
    """Returns the script run.sh executes, stopping at the first failure."""
    lines = ["#!/bin/bash", f"# job {job.name} (stage {job.stage}), generated by src/experiments", "set -euo pipefail"]
    dirs = output_dirs(job)
    if dirs:
        lines.append(shlex.join(["mkdir", "-p", *dirs]))
    for i, c in enumerate(job.commands):
        lines.append(" ".join([f"{k}={shlex.quote(v)}" for k, v in sorted(job.cmd_env.get(i, {}).items())] + [shlex.join(c)]))
    return "\n".join(lines) + "\n"


def script_path(m: Manifest, job: Job, suffix: str = "sh") -> str:
    return os.path.join(m.path_of("state_root"), "run", "jobs", f"{job.name}.{suffix}")


def sbatch_line(m: Manifest, job: Job, env: dict[str, str], deps: list[str] | None = None) -> list[str]:
    """Returns the sbatch argv of the job itself."""
    argv = ["sbatch", "--parsable", *sbatch_options(m, job), export_option(env)]
    if deps:
        argv.append("--dependency=" + ",".join(deps))
    if job.wrapper:
        return [*argv, job.wrapper, *job.commands[0][1:]]
    return [*argv, RUN_SH, script_path(m, job)]


def wait_line(m: Manifest, job: Job, env: dict[str, str]) -> list[str]:
    """Returns the sbatch argv of a job's waiter, which resubmits itself before its time limit."""
    w, cfg = job.wait, m["waiters"]
    for path in [*w.files, w.dirs_json, w.dirs_file, w.idle_dir, *w.alive_names]:
        if "," in path:
            raise ValueError(f"{job.name}: wait_for_files takes comma-separated lists, so this path/name may not contain a comma: {path!r}")
    opts = ["sbatch", "--parsable", *sbatch_options(m, job, "waiter", f"{job.slurm_name(m)}.wait"), "--signal=B:TERM@300", export_option(env), WAIT_SH]
    if w.files:
        opts += ["--files", ",".join(w.files)]
    if w.dirs_json:
        opts += ["--dirs-json", w.dirs_json, "--dirs-file", w.dirs_file]
    if w.idle_dir:
        opts += ["--idle-dir", w.idle_dir, "--max-idle-h", str(cfg["max_idle_hours"])]
    if w.alive_names:
        opts += ["--alive-names", ",".join(w.alive_names)]
    return [*opts, "--poll", str(cfg["poll_seconds"]), "--resubmit-margin", str(cfg["resubmit_margin_seconds"]), "--", script_path(m, job, "launch.sh")]


def launch_text(m: Manifest, job: Job, env: dict[str, str]) -> str:
    """Returns the script the waiter runs once its files exist."""
    if job.mode == "waiter_run":
        return script_text(job)
    return "#!/bin/bash\nset -euo pipefail\n" + shlex.join(sbatch_line(m, job, env)) + "\n"
