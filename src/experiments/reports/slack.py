"""Estimates schedule slack to a hard compute stop from the state file."""

import argparse
import datetime as dt
import json
import os
from typing import Any

from experiments.config.manifest import load
from experiments.state import state_path

STAGES = ("0a_grid", "G0a", "0b", "G0b", "1", "G1", "2")
STAGE_DAYS = {"0a_grid": 0.5, "G0a": 0.25, "0b": 1.5, "G0b": 0.25, "1": 2.5, "G1": 0.25, "2": 1.5}  # estimated pure-compute days; G* are manual gates
GATES = ("G0a", "G0b", "G1")


def stage_fractions(jobs: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Returns the share of each stage's non-superseded jobs that are done."""
    out = {}
    for s in STAGES:
        recs = [r for r in jobs.values() if r.get("stage") == s and r.get("status") != "superseded"]
        out[s] = sum(r.get("status") == "done" for r in recs) / len(recs) if recs else 0.0
    return out


def plan(frac: dict[str, float], decisions: dict[str, Any], today: dt.date, stop: dt.date, queue_factor: float) -> dict[str, Any]:
    remaining = {}
    for s in STAGES:
        gate_done = s in GATES and bool(decisions.get(s))
        remaining[s] = 0.0 if gate_done else STAGE_DAYS[s] * (1 - frac[s]) * (1 if s in GATES else queue_factor)
    first = next((s for s in STAGES if remaining[s] > 0), None)
    days_left = sum(remaining.values())
    finish = today + dt.timedelta(days=days_left)
    after_g0a = sum(remaining[s] for s in STAGES[STAGES.index("G0a") + 1:])
    return {
        "remaining_days": remaining,
        "next_stage": first,
        "projected_finish": finish,
        "slack_days": (stop - finish).days,
        "latest_g0a": stop - dt.timedelta(days=after_g0a),
        "latest_g0a_today_if_decided": today + dt.timedelta(days=after_g0a) <= stop,
    }


def render(p: dict[str, Any], today: dt.date, stop: dt.date, queue_factor: float) -> str:
    lines = [f"today {today}  hard stop {stop}  queue factor x{queue_factor:g} (pure-compute estimates, see STAGE_DAYS)"]
    lines += [f"  {s:8s} {d:5.1f} days remaining" for s, d in p["remaining_days"].items()]
    lines.append(f"next open stage: {p['next_stage']}; projected finish {p['projected_finish']} -> slack {p['slack_days']:+d} days")
    lines.append(f"latest G0a decision that still finishes by the stop: {p['latest_g0a']}")
    if p["slack_days"] < 0:
        lines.append("OVER BUDGET: drop work (fewer candidates) or lower the factor only if the queue is empty")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Schedule slack to a hard compute stop, from the state file only.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--stop", default="2026-11-22", help="hard compute stop date")
    ap.add_argument("--queue-factor", type=float, default=2.0, help="queue-wait multiplier on the job stages' compute days")
    args = ap.parse_args(argv)
    m = load(args.manifest)
    path = state_path(m)
    if not os.path.exists(path):
        raise SystemExit(f"no state file at {path}: run the driver on the cluster first (or copy state.json here)")
    with open(path) as f:
        state = json.load(f)
    today = dt.date.today()
    stop = dt.date.fromisoformat(args.stop)
    p = plan(stage_fractions(state.get("jobs", {})), state.get("decisions", {}), today, stop, args.queue_factor)
    print(render(p, today, stop, args.queue_factor))
    return 1 if p["slack_days"] < 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
