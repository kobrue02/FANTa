"""Materializes, plans and submits the job graph stage by stage."""

import os
import shlex
import time
from dataclasses import dataclass
from typing import Any, Callable

from common.utils import run_info
from experiments import graph
from experiments.slurm import jobs as J, status as S
from experiments.config import wandb_wiring as W
from experiments.config.manifest import Manifest
from experiments.state import ACTIVE, State
from experiments.slurm.submit import LocalRunner, SubmitError, Submitter, parse_sweep_path

PREREQ = {"0a_sweep": None, "0a_grid": "G0a_i", "0b": "G0a", "1": "G0b", "2": "G1", "vs_sweep": "G0b"}  # a gate (must be decided) or a stage (must be done)
EXIT_GATE_OPEN = 3


class StageBlocked(RuntimeError):
    """A prerequisite is not satisfied or an earlier job of the stage failed."""


def synthetic_meta(path: str) -> dict[str, Any]:
    """Stand-in shards_meta for dry-run, before the merge exists."""
    return {"total_tokens": 3_000_000_000, "schema_version": 2, "spec": {"name": "dry-run", "hash": "0" * 64}, "tokenizer": {}, "synthetic": True}


def strip_header(text: str) -> str:
    """Drops leading comment lines, since the header carries the manifest hash."""
    lines = text.splitlines()
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    return "\n".join(lines[i:])


def check_project_root(manifest_root: str | None, cwd: str, exists: Any = os.path.exists) -> str | None:
    """Returns an error text if the wrappers' hard-coded checkout differs from the driver's."""
    if not manifest_root or not exists(manifest_root):
        return None
    if os.path.realpath(manifest_root) != os.path.realpath(cwd):
        return (f"the driver runs from {os.path.realpath(cwd)} but the jobs (repo wrappers) cd into {manifest_root}: outputs would land in a different "
                "checkout than the one this driver looks at. Run it from that checkout or pass --allow-other-checkout")
    return None


@dataclass
class Plan:
    stage: str
    jobs: list[J.Job]
    gate: bool = False


class Runner:
    def __init__(self, m: Manifest, state: State, submitter: Submitter | None = None, local: Any = None, out: Callable[[str], None] = print,
                 view_factory: Callable[[], S.View | None] | None = None, sleep: Callable[[float], None] = time.sleep):
        self.m, self.state, self.submitter = m, state, submitter
        self.local = local or LocalRunner()
        self.out, self.view_factory, self.sleep = out, view_factory or (lambda: None), sleep
        self.lost_grace_min = S.LOST_GRACE_MIN

    # ---- building ----

    def ctx(self, dry: bool) -> graph.Ctx:
        c = graph.make_ctx(self.m, self.state.decisions)
        if dry:
            c.meta_reader = synthetic_meta
        return c

    def plan(self, stages: list[str]) -> list[Plan]:
        """Returns the linked jobs per stage; undecided gates give projected placeholders."""
        ctx = self.ctx(dry=True)
        out = []
        for st in stages:
            if st in graph.GATE_STAGES:
                out.append(Plan(st, [], gate=True))
                continue
            js = graph.build_stage(ctx, st)
            gate = graph.PROJECTED_UNTIL.get(st)
            for j in js:
                j.projected = gate is not None and gate not in self.state.decisions
            out.append(Plan(st, js))
        self.last_ctx = ctx
        return out

    def materialize(self, ctx: graph.Ctx, jobs: list[J.Job], stage: str | None = None) -> None:
        """Writes configs, specs and job scripts and creates wrapper output directories.

        Refuses to change files of a stage that already has submitted jobs.
        """
        files = dict(ctx.files)
        for j in jobs:
            env = J.job_env(self.m, j, ctx.spec_hash)
            if not j.wrapper and j.mode != "local":
                files[J.script_path(self.m, j)] = J.script_text(j)
            if j.mode in ("waiter_run", "waiter_sbatch"):
                files[J.script_path(self.m, j, "launch.sh")] = J.launch_text(self.m, j, env)
        changed = [p for p, t in files.items() if os.path.exists(p) and strip_header(open(p).read()) != strip_header(t)]
        started = [n for n, r in self.state.jobs.items() if (stage is None or r.get("stage") == stage) and r.get("status") not in ("planned", "superseded", None)]
        if changed and started:
            raise StageBlocked(f"{len(changed)} generated file(s) would change although {len(started)} job(s) of stage {stage} were already submitted "
                               f"(e.g. {changed[0]}); rewriting would alter queued jobs. Use a new experiment id, or move the old run directory away yourself")
        for path, text in files.items():
            if os.path.exists(path) and strip_header(open(path).read()) == strip_header(text):
                continue
            self._write(path, text)
        for j in jobs:
            for d in J.output_dirs(j) if j.wrapper else []:
                os.makedirs(d, exist_ok=True)  # wrapper jobs have no script, so create their output directories here
        os.makedirs(self.m.path_of("logs_root"), exist_ok=True)

    @staticmethod
    def _write(path: str, text: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    # ---- dry-run rendering ----

    def describe(self, plans: list[Plan]) -> str:
        m = self.m
        lines = [f"experiment {m.id} ({m['kind']}) manifest {m.hash[:12]} W&B group {m.id}"]
        first: dict[str, str] = {}
        counts: dict[str, int] = {}
        for p in plans:
            if p.gate:
                lines.append(f"\n=== gate {p.stage}: " + ("decided" if p.stage in self.state.decisions else "stops for owner review (decide --gate " + p.stage + ") unless --auto-gates"))
                continue
            lines.append(f"\n=== stage {p.stage}: {len(p.jobs)} job(s)" + (" [gate not decided: candidates are placeholders]" if any(j.projected for j in p.jobs) else ""))
            counts[p.stage] = len(p.jobs)
            for j in p.jobs:
                lines += self._describe_job(j, first)
        lines.append("\n=== summary: jobs per stage " + ", ".join(f"{k}={v}" for k, v in counts.items()) + f"; total {sum(counts.values())}")
        lines.append("=== first full command per job type:")
        lines += [f"  {t}: {c}" for t, c in first.items()]
        return "\n".join(lines)

    def _describe_job(self, j: J.Job, first: dict[str, str]) -> list[str]:
        m = self.m
        r = m.resources(j.jtype)
        env = J.job_env(m, j, "<spec-hash>")
        if j.mode == "local":
            argv = j.commands[0]
            res = "login node"
        elif j.mode == "sbatch":
            argv = J.sbatch_line(m, j, env, [f"{k}:<{n}>" for n, k in j.deps])
            res = f"{r['partition']} gpus={r['gpus']} {r['time']}"
        else:
            argv = J.wait_line(m, j, env)
            res = f"waiter (cpu) -> then {r['partition']} gpus={r['gpus']} {r['time']}" if j.mode == "waiter_sbatch" else "waiter runs it on cpu"
        lines = [f"  {j.name}  [{j.jtype}, {j.mode}, {res}]"]
        if j.deps:
            lines.append("      deps: " + ", ".join(f"{k}:{n}" for n, k in j.deps))
        if not j.wait.empty():
            w = j.wait
            lines.append(f"      waits for: files={w.files[:3]}{'...' if len(w.files) > 3 else ''}" + (f" every {w.dirs_file} of {w.dirs_json}" if w.dirs_json else "")
                         + (f"; alive while queued: {w.alive_names[:2]}" if w.alive_names else ""))
        if j.needs:
            lines.append(f"      reads outputs of stage(s): {', '.join(j.needs)} (checked before submission)")
        if j.needs_files:
            lines.append(f"      needs before submission: {j.needs_files[0]}")
        if j.env:
            lines.append("      job env: " + " ".join(f"{k}={v}" for k, v in sorted(j.env.items())))
        lines.append(f"      outputs: {j.outputs[:2]}{'...' if len(j.outputs) > 2 else ''}" if j.outputs else "      outputs: (none: done = COMPLETED)")
        for c in j.commands:
            lines.append("      cmd: " + shlex.join(c))
        for sp in j.runs:
            lines.append(f"      wandb run: {sp.name}  id={sp.run_id}  project={sp.project}  (command {sp.cmd_index}: {sp.label})")
        keys = ("WANDB_RUN_GROUP", "WANDB_RUN_ID", "WANDB_NAME", "EXPERIMENT_ROLE", "EXPERIMENT_CONTROL_OF", "EXPERIMENT_FACTORS", "EXPERIMENT_EVAL_VARIANT")
        if j.runs or j.group:
            lines.append("      env: " + " ".join(f"{k}={env[k]}" for k in keys if k in env) + (f" | per-command: {j.cmd_env}" if j.cmd_env else ""))
        if j.mode != "local":
            short = [("--export=ALL,WANDB_RUN_GROUP=" + m.id + ",... (+7 EXPERIMENT_*/WANDB_NOTES vars)") if a.startswith("--export=") else a for a in argv]
            lines.append("      sbatch: " + shlex.join(short))
        if j.note:
            lines.append(f"      note: {j.note}")
        first.setdefault(j.jtype, shlex.join(j.commands[0]))
        return lines

    # ---- running ----

    def prereq_error(self, stage: str) -> str | None:
        need = PREREQ[stage]
        if need is None:
            return None
        if need in graph.GATE_STAGES:
            if need not in self.state.decisions:
                return f"gate {need} is not decided: review it with `decide --gate {need}` and record it with `--apply`"
            ab = self.state.decisions[need].get("ablation") if need == "G1" else None
            if ab and ab.get("enabled") and ab.get("placeholder") and not self.state.decisions[need].get("accepted_placeholders"):
                return (f"the stage-2 ablation target {ab.get('label')!r} is still a PLACEHOLDER: choose it with `decide --gate G1 --redo --apply --ablation-label ... "
                        "--ablation-override k=v` or accept it explicitly with --accept-placeholders")
            return None
        return None if S.stage_status(self.state, need) == "done" else f"stage {need} is not done (status: {S.stage_status(self.state, need)})"

    def refresh(self) -> None:
        with self.state.locked():
            S.refresh(self.state, self.view_factory(), lost_grace_min=self.lost_grace_min)

    def run_stage(self, stage: str, retry_failed: bool = False) -> dict[str, list[str]]:
        """Submits the stage's pending jobs under the state lock."""
        with self.state.locked():
            return self._run_stage(stage, retry_failed)

    def _run_stage(self, stage: str, retry_failed: bool) -> dict[str, list[str]]:
        """Returns the submitted, skipped, done and blocked job names."""
        if stage in graph.GATE_STAGES:
            raise StageBlocked(f"{stage} is a gate: use `decide --gate {stage}`")
        err = self.prereq_error(stage)
        if err:
            raise StageBlocked(f"stage {stage}: {err}")
        self.refresh()
        ctx = self.ctx(dry=False)
        jobs = graph.build_stage(ctx, stage)
        waiting = [(j.name, f) for j in jobs if self.state.jobs.get(j.name, {}).get("status") not in (*ACTIVE, "done") for f in j.needs_files if not os.path.exists(f)]
        if waiting:
            raise StageBlocked(f"{len(waiting)} job(s) of stage {stage} need the spec cache, which is not complete (e.g. {waiting[0][0]} needs {waiting[0][1]}): wait for stage 0a_sweep's "
                               "0a.data_cache / 0a.data_cache_variants, or fill it by hand with `python -m scripts.data_prep.fill_spec_cache --spec <spec> --cache-dir <dir> [--roles tokenizer_train_anchor,tokenizer_train_text,tuning_dev,tokenizer_eval]` "
                               "(the eval jobs wait for <dir>/<spec hash>/tokenizer_eval.ok: `touch` it after a successful 4-role fill)")
        for n in {n for j in jobs for n in j.needs}:
            if S.stage_status(self.state, n) != "done":
                raise StageBlocked(f"stage {stage} reads outputs of stage {n}, which is not done")
        names = {j.name for j in jobs}
        for n, rec in self.state.jobs.items():  # jobs of this stage that the current graph no longer has
            if rec.get("stage") == stage and n not in names and rec.get("status") != "superseded":
                rec["status"], rec["detail"] = "superseded", "no longer part of the graph"
        self.materialize(ctx, jobs, stage)
        res: dict[str, list[str]] = {"submitted": [], "skipped": [], "done": [], "blocked": []}
        failed = [j.name for j in jobs if self.state.jobs.get(j.name, {}).get("status") == "failed"]
        if failed and not retry_failed:
            raise StageBlocked(f"stage {stage}: failed job(s) {failed}; see `status` for the logs, then fix and re-run with --retry-failed "
                               "(finished jobs are never resubmitted)")
        for j in jobs:
            rec = self.state.jobs.get(j.name, {})
            if j.outputs and all(os.path.exists(o) for o in j.outputs):
                self.state.record_job(j.name, **self._record(j, ctx, status="done", keep=rec))
                res["done"].append(j.name)
                continue
            if rec.get("status") in ACTIVE or rec.get("status") == "done":
                res["skipped"].append(j.name)
                continue
            if any(self.state.jobs.get(a, {}).get("status") in ("failed", "blocked") for a in j.after):
                self.state.record_job(j.name, **self._record(j, ctx, status="blocked", keep=rec))
                res["blocked"].append(j.name)
                continue
            self._submit(j, ctx, rec)
            res["submitted"].append(j.name)
        return res

    def _record(self, j: J.Job, ctx: graph.Ctx, status: str, keep: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
        r = self.m.resources(j.jtype)
        base = dict(keep or {})
        base.update({"stage": j.stage, "jtype": j.jtype, "status": status, "outputs": j.outputs, "spec_hash": ctx.spec_hash, "mode": j.mode,
                     "git_commit": self.state.data["git_commit"], "wandb_group": self.m.id, "slurm_name": j.slurm_name(self.m), "wrapper": j.wrapper,
                     "resubmits": r["resubmits"], "meta": j.meta, "after": j.after, "deps": [list(d) for d in j.deps],
                     "commands": j.commands, "manifest_hash": self.m.hash, **extra})
        return base

    def _submit(self, j: J.Job, ctx: graph.Ctx, old: dict[str, Any]) -> None:
        m = self.m
        if graph.SWEEP_PLACEHOLDER in " ".join(" ".join(c) for c in j.commands):
            path = self.state.decisions.get("sweep", {}).get("path") or m["sweep"]["sweep_path"]
            if not path:
                raise StageBlocked(f"{j.name} needs the W&B sweep path, but the sweep was not registered (job sweep.register failed or was skipped)")
            j.commands = [[a.replace(graph.SWEEP_PLACEHOLDER, path) for a in c] for c in j.commands]
        if graph.SWEEP_ID_PLACEHOLDER in j.group:
            path = self.state.decisions.get("sweep", {}).get("path") or m["sweep"]["sweep_path"]
            j.group = j.group.replace(graph.SWEEP_ID_PLACEHOLDER, path.rsplit("/", 1)[-1] if path else "unregistered")
        if j.mode == "local":
            rc, text = self.local.run(j.commands[0])
            self.state.record_job(j.name, **self._record(j, ctx, status="done" if rc == 0 else "failed", keep=old, returncode=rc, submitted_at=run_info.utc_now(),
                                                          detail=text[-400:], output=text[-4000:]))
            if rc != 0:
                raise StageBlocked(f"{j.name} failed (exit {rc}): {text[-300:]}")
            if j.meta.get("role") == "sweep_register":
                try:
                    path = parse_sweep_path(text)
                except SubmitError as e:
                    self.state.record_job(j.name, status="failed", detail=str(e), output=text[-4000:])
                    raise StageBlocked(str(e)) from e
                self.state.decisions["sweep"] = {"path": path, "registered_at": run_info.utc_now()}
                self.state.save()
            return
        env = J.job_env(m, j, ctx.spec_hash)
        if j.mode == "sbatch":
            ids = []
            for n, kind in j.deps:
                dep = self.state.jobs.get(n)
                if dep and (dep.get("status") == "done" or (dep.get("outputs") and all(os.path.exists(o) for o in dep["outputs"]))):
                    continue  # a finished job's id may have aged out, and sbatch would reject the dependency
                if not dep or not dep.get("id"):
                    raise StageBlocked(f"{j.name} depends on {n}, which has no SLURM id (not submitted)")
                ids.append(f"{kind}:{dep['id']}")
            argv = J.sbatch_line(m, j, env, ids)
        else:
            argv = J.wait_line(m, j, env)
        if any(a == "--dependency=afterok:" for a in argv):
            raise AssertionError("empty dependency")
        W.register_job(m, j)  # record run ids before the job can start
        job_id = self.submitter.submit(argv)  # type: ignore[union-attr]
        self.state.record_job(j.name, **self._record(j, ctx, status="submitted", keep=old, id=job_id, sbatch=shlex.join(argv), submitted_at=run_info.utc_now(), detail=""))
        self.out(f"submitted {j.name}: {job_id}")

    # ---- walking the stages ----

    def wait_stage(self, stage: str, poll_s: float, timeout_s: float) -> None:
        """Blocks until the stage is done; raises on a failed job or timeout."""
        waited = 0.0
        while True:
            self.refresh()
            st = S.stage_status(self.state, stage)
            if st == "done":
                return
            if st == "failed":
                raise StageBlocked(f"stage {stage} failed (see `status`)")
            if waited >= timeout_s:
                raise StageBlocked(f"stage {stage} not done after {timeout_s:.0f}s")
            self.sleep(poll_s)
            waited += poll_s
