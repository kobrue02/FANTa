"""CLI of the experiment driver: plan, run, status, decide, report, validate."""

import argparse
import json
import os
import sys
from typing import Any, Callable

from common.wandb_utils import registry as wandb_registry
from experiments import gates, graph, verify as verify_mod
from experiments.reports import report as report_mod
from experiments.slurm import status as S
from experiments.config import wandb_wiring
from experiments.config.manifest import Manifest, ManifestError, load
from experiments.slurm.runner import EXIT_GATE_OPEN, Runner, StageBlocked, check_project_root
from experiments.state import State, StateError, StateLocked, state_path
from experiments.slurm.submit import SbatchSubmitter, SubmitError

GATE_UNLOCKS = {"G0a_i": "0a_grid", "G0a": "0b", "G0b": "1", "G1": "2"}


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--manifest", required=True, help="configs/experiments/<name>.yml")
    p.add_argument("--lost-grace-minutes", type=float, default=S.LOST_GRACE_MIN, help="minutes before a job unknown to squeue and sacct counts as lost")
    p.add_argument("--accept-manifest-change", action="store_true", help="continue a state created under a different manifest hash")


def select_stages(args: argparse.Namespace, m: Manifest | None = None) -> list[str]:
    order = list(graph.active_stages(m) if m is not None else graph.STAGES)
    for flag in ("stage", "only"):
        v = getattr(args, flag, None)
        if v:
            if v not in order:
                raise SystemExit(f"unknown stage {v!r}; stages: {order}")
            return [v]
    start = getattr(args, "from_stage", None)
    if start:
        if start not in order:
            raise SystemExit(f"unknown stage {start!r}; stages: {order}")
        return order[order.index(start):]
    return order


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m experiments", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        s = sub.add_parser(name, help="print the job graph (plan) / submit stages (run)")
        add_common(s)
        s.add_argument("--stage", default=None)
        s.add_argument("--only", default=None, help="alias of --stage")
        s.add_argument("--from", dest="from_stage", default=None, help="this stage and everything after it")
        if name == "run":
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--auto-gates", action="store_true", help="wait for each stage and decide its gate automatically")
            s.add_argument("--allow-other-checkout", action="store_true", help="skip the check that the job wrappers cd into this checkout")
            s.add_argument("--retry-failed", action="store_true")
            s.add_argument("--poll-seconds", type=float, default=300.0)
            s.add_argument("--timeout-hours", type=float, default=72.0, help="maximum wait per stage with --auto-gates")
    s = sub.add_parser("status", help="job and stage status from sacct and squeue")
    add_common(s)
    s.add_argument("--sacct-file", default=None)
    s.add_argument("--squeue-file", default=None)
    s.add_argument("--since", default="2026-01-01", help="sacct --starttime")
    s = sub.add_parser("resolve", help="manually mark jobs done or failed, without resubmitting")
    add_common(s)
    s.add_argument("--job", action="append", required=True, help="job name, repeatable")
    s.add_argument("--as", dest="as_status", choices=["done", "failed"], required=True)
    s.add_argument("--reason", required=True, help="stored with your user name and the time")
    s = sub.add_parser("decide", help="apply a gate's predeclared rule and print the ranked table")
    add_common(s)
    s.add_argument("--gate", required=True, choices=list(GATE_UNLOCKS))
    s.add_argument("--apply", action="store_true", help="record the decision and unlock the next stage")
    s.add_argument("--allow-partial", action="store_true", help="decide despite missing result files")
    s.add_argument("--redo", action="store_true", help="replace an existing decision")
    s.add_argument("--keep", default=None, help="G0a: comma-separated candidate ids to keep")
    s.add_argument("--promote", default=None, help="G0b: comma-separated G0a keepers, best first")
    s.add_argument("--allow-fewer", action="store_true", help="G0b: allow fewer --promote ids than gates.G0b.promote")
    s.add_argument("--weights", default=None, help="G0a_i: lambda_fair=..,lambda_rate=..,target_rate_anchor=..")
    s.add_argument("--fanta-rank", type=int, default=None, help="G1: G0b rank of the FANTA to treat as best")
    s.add_argument("--ablation-label", default=None, help="G1: label of the stage-2 ablation")
    s.add_argument("--ablation-override", default=None, help="G1: ablation decoder overrides as key=value,key=value")
    s.add_argument("--accept-placeholders", action="store_true", help="G1: launch stage 2 with the manifest's placeholder ablation")
    s = sub.add_parser("report", help="summary table over manifests of the same kind")
    s.add_argument("--manifest", required=True, nargs="+")
    s.add_argument("--out-md", default=None)
    s.add_argument("--out-json", default=None)
    s = sub.add_parser("runs", help="list the W&B runs registered at submit time")
    add_common(s)
    s.add_argument("--format", choices=["paste", "json", "ids"], default="paste")
    s.add_argument("--state", action="store_true", help="also query each run's W&B state")
    s = sub.add_parser("validate", help="load the manifest and build the projected graph")
    add_common(s)
    s = sub.add_parser("verify", help="check the manifest's cluster-side assumptions")
    add_common(s)
    return p


def open_runner(args: argparse.Namespace, m: Manifest, submitter: Any, local: Any, out: Callable[[str], None], view_factory: Any, create: bool = True) -> Runner:
    ctx = graph.make_ctx(m)
    state = State.open(m, ctx.spec_hash, ctx.spec_path, getattr(args, "accept_manifest_change", False))
    r = Runner(m, state, submitter, local, out, view_factory)
    r.lost_grace_min = getattr(args, "lost_grace_minutes", S.LOST_GRACE_MIN)
    return r


def view_from_args(args: argparse.Namespace) -> Callable[[], S.View | None]:
    def make() -> S.View | None:
        if getattr(args, "sacct_file", None) or getattr(args, "squeue_file", None):
            rd = lambda p: open(p).read() if p else ""  # noqa: E731
            return S.View.from_text(rd(args.sacct_file), rd(args.squeue_file))
        return S.View.from_cluster(getattr(args, "since", "2026-01-01"))
    return make


def cmd_run(args: argparse.Namespace, m: Manifest, submitter: Any, local: Any, out: Callable[[str], None], view_factory: Any, sleep: Any) -> int:
    stages = select_stages(args, m)
    runner = open_runner(args, m, submitter or SbatchSubmitter(), local, out, view_factory)
    if sleep:
        runner.sleep = sleep
    if getattr(args, "dry_run", False) or args.cmd == "plan":
        out(runner.describe(runner.plan(stages)))
        return 0
    err = check_project_root(m.raw["env_defaults"].get("PROJECT_ROOT"), os.getcwd())
    if err and not args.allow_other_checkout:
        raise StageBlocked(err)
    for st in stages:
        if st in graph.GATE_STAGES:
            if st in runner.state.decisions:
                continue
            if not args.auto_gates:
                out(f"\nSTOP at gate {st}: wait for stage {graph.GATE_STAGES[st]} to finish, then review and decide:\n{stop_hint(m, st)}")
                return EXIT_GATE_OPEN
            runner.wait_stage(graph.GATE_STAGES[st], args.poll_seconds, args.timeout_hours * 3600)
            do_decide(m, runner.state, st, apply=True, allow_partial=False, redo=False, weights=None, out=out, auto=True)
            continue
        res = runner.run_stage(st, retry_failed=args.retry_failed)
        out(f"stage {st}: submitted {len(res['submitted'])}, already in queue {len(res['skipped'])}, finished {len(res['done'])}, blocked {len(res['blocked'])}")
        if res["blocked"]:
            out("  blocked by failed predecessors: " + ", ".join(res["blocked"]))
    return 0


def _ids(text: str | None) -> list[str] | None:
    return [x.strip() for x in text.split(",") if x.strip()] if text else None


def stop_hint(m: Manifest, gate: str) -> str:
    """Commands to print when a gate stops for review."""
    base = f"  python -m experiments decide --manifest {m.path} --gate {gate}"
    extra = {"G0a_i": " --weights lambda_fair=..,lambda_rate=..,target_rate_anchor=..", "G0a": " --keep <ids>", "G0b": " --promote <ids in rank order> [--allow-fewer]",
             "G1": " --fanta-rank <N> [--ablation-label L --ablation-override k=v]"}[gate]
    return (f"{base}   (prints the FULL table of every metric and the rule's suggestion; also written to run/decisions/{gate}_full.csv/.md)\n"
            f"{base}{extra} --apply   (YOUR choice; without the manual flag --apply records the rule's suggestion)")


def parse_weights(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    return {k.strip(): float(v) for k, v in (kv.split("=", 1) for kv in text.split(","))}


def parse_overrides(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    import yaml

    return {k.strip(): yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in text.split(","))}


def do_decide(m: Manifest, state: State, gate: str, *, apply: bool, allow_partial: bool, redo: bool, weights: dict[str, float] | None,
              out: Callable[[str], None], auto: bool = False, fetch: Any = None, fanta_rank: int | None = None, ablation_label: str | None = None,
              ablation_override: dict[str, Any] | None = None, accept_placeholders: bool = False, keep: list[str] | None = None,
              promote: list[str] | None = None, allow_fewer: bool = False) -> None:
    for flag, ids, want in (("--keep", keep, "G0a"), ("--promote", promote, "G0b")):
        if ids and gate != want:
            raise gates.GateError(f"{flag} is for gate {want}, not {gate}")
    with state.locked():  # locked() re-reads the state, so a concurrent driver's records are not overwritten
        _decide(m, state, gate, apply, allow_partial, redo, weights, out, auto, fetch, fanta_rank, ablation_label, ablation_override, accept_placeholders, keep, promote, allow_fewer)


def _decide(m, state, gate, apply, allow_partial, redo, weights, out, auto, fetch, fanta_rank, ablation_label, ablation_override, accept_placeholders, keep=None, promote=None, allow_fewer=False) -> None:  # type: ignore[no-untyped-def]
    if gate in state.decisions and apply and not redo:
        raise gates.GateError(f"{gate} is already decided (use --redo to replace it; stages built from it become stale)")
    if gate == "G0a_i":
        decision, table = gates.decide_sweep(m, state, fetch, weights)
    elif gate == "G0a":
        res, decision, table = gates.decide_grid(m, state, allow_partial, keep)
    elif gate == "G0b":
        res, decision, table = gates.decide_finalists(m, state, allow_partial, promote, allow_fewer)
    else:
        decision, table = gates.decide_confirm(m, state, fanta_rank, ablation_label, ablation_override, accept_placeholders, allow_partial)
    out(f"gate {gate}:\n{table}\n")
    out("decision: " + json.dumps({k: v for k, v in decision.items() if k in ("weights", "keep", "promote", "trial", "objective", "fanta_rank", "ablation", "manual", "rule_suggestion")}, default=str)[:1500])
    if apply:
        if gate in state.decisions:
            state.data.setdefault("decision_history", []).append({"gate": gate, "decision": state.decisions[gate]})
        gates.apply_decision(m, state, gate, decision, table, auto)
        out(f"recorded {gate} in {state.path}; stage {GATE_UNLOCKS[gate]} is unlocked")
    else:
        out("(not recorded: add --apply to record this decision and unlock the next stage)")


def live_states(recs: list[dict[str, Any]], api: Any = None, out: Callable[[str], None] = print) -> dict[str, str]:
    """Returns {run_id: W&B state}, or {} plus a note on any failure."""
    try:
        from scripts.analysis import wandb_pull

        api = api or __import__("wandb").Api(timeout=15)
    except Exception as e:  # noqa: BLE001
        out(f"# live state unavailable ({type(e).__name__}); showing the registry only")
        return {}
    states = {}
    for r in recs:
        info = wandb_pull.fetch(api, {"path": wandb_registry.run_path(r)}, retries=1, sleep=0.0)
        if "error" not in info:
            states[str(r["run_id"])] = str(info.get("state"))
    if recs and not states:
        out("# live state unavailable (no run could be fetched); showing the registry only")
    return states


def cmd_runs(m: Manifest, fmt: str, with_state: bool, out: Callable[[str], None], api: Any) -> int:
    path = wandb_wiring.registry_file(m)
    recs = wandb_registry.read_registry(path)
    if not recs:
        out(f"no runs registered yet in {path} (they are recorded when jobs are submitted)")
        return 0
    states = live_states(recs, api, out) if with_state else {}
    if fmt == "json":
        out(json.dumps([{**r, "state": states.get(str(r["run_id"]), r.get("state"))} for r in recs], indent=1))
    elif fmt == "ids":
        out("ids: " + ",".join(f"{r['project']}/{r['run_id']}" for r in recs))
    else:
        out(wandb_registry.paste_block(recs, states))
    return 0


def main(argv: list[str] | None = None, *, submitter: Any = None, local: Any = None, out: Callable[[str], None] = print, view: Any = None,
         sleep: Any = None, fetch: Any = None, wandb_api: Any = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "report":
            items = [(m, State.read(m)) for m in (load(p) for p in args.manifest)]
            rep = report_mod.build(items)
            first = items[0][0]
            md = args.out_md or os.path.join(first.path_of("results_root"), "report.md")
            js = args.out_json or os.path.join(first.path_of("results_root"), "report.json")
            os.makedirs(os.path.dirname(md), exist_ok=True)
            with open(md, "w") as f:
                f.write(report_mod.render_markdown(rep))
            with open(js, "w") as f:
                json.dump(rep, f, indent=1, default=str)
            out(report_mod.render_markdown(rep))
            out(f"wrote {md} and {js}")
            return 0
        m = load(args.manifest)
        view_factory = (lambda: view) if view is not None else view_from_args(args)
        if args.cmd == "validate":
            runner = open_runner(args, m, None, None, out, view_factory)
            plans = runner.plan([s for s in graph.active_stages(m) if s not in graph.GATE_STAGES])
            out(f"manifest ok: {m.id} ({m['kind']}) hash {m.hash[:12]}; projected graph: " + ", ".join(f"{p.stage}={len(p.jobs)}" for p in plans))
            return 0
        if args.cmd == "runs":
            return cmd_runs(m, args.format, args.state, out, wandb_api)
        if args.cmd == "verify":
            checks = verify_mod.run_checks(m)
            out(verify_mod.render(checks))
            return 1 if any(c.status == "FAIL" for c in checks) else 0
        if args.cmd == "status":
            state = open_runner(args, m, None, None, out, view_factory).state if args.accept_manifest_change else State.read(m)
            v = view_factory()
            with state.locked():
                S.refresh(state, v, lost_grace_min=args.lost_grace_minutes)
            out(S.render_status(state, m.path_of("logs_root"), v))
            return 1 if any(r["status"] == "failed" for r in state.jobs.values()) else 0
        if args.cmd == "resolve":
            import getpass

            st = open_runner(args, m, None, None, out, view_factory).state if args.accept_manifest_change else State.read(m)
            try:
                queued = S.queued_jobs(st, args.job, view_factory())
            except ValueError:
                queued = None  # only failed or done records can then be resolved
            changed = st.resolve(args.job, args.reason, getpass.getuser(), args.as_status, queued)
            out(f"resolved {args.as_status}: {', '.join(changed)} (audit record in the state; nothing resubmitted)")
            return 0
        if args.cmd == "decide":
            if args.gate == "G0a_i" and args.weights and not os.path.exists(state_path(m)):
                open_runner(args, m, None, None, out, view_factory).state.save()  # save here: offline weights may be recorded before any job has run
            state = State.read(m)
            with state.locked():
                S.refresh(state, view_factory(), lost_grace_min=args.lost_grace_minutes)
            do_decide(m, state, args.gate, apply=args.apply, allow_partial=args.allow_partial, redo=args.redo, weights=parse_weights(args.weights), out=out, fetch=fetch,
                      fanta_rank=args.fanta_rank, ablation_label=args.ablation_label, ablation_override=parse_overrides(args.ablation_override),
                      accept_placeholders=args.accept_placeholders, keep=_ids(args.keep), promote=_ids(args.promote), allow_fewer=args.allow_fewer)
            return 0
        return cmd_run(args, m, submitter, local, out, view_factory, sleep)
    except (ManifestError, StateError, StateLocked, StageBlocked, gates.GateError, report_mod.ReportError, SubmitError) as e:
        out(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
