"""Shared helpers of the experiment-driver tests."""

import json
import os
from typing import Any

import yaml

from experiments import graph
from experiments.config import manifest
from experiments.slurm.runner import Runner
from experiments.state import State


REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

REAL = os.path.join(REPO, "configs/experiments/aligned_v1.yml")

SMOKE = os.path.join(REPO, "configs/experiments/aligned_v1_smoke.yml")

V2 = os.path.join(REPO, "configs/experiments/aligned_v2.yml")

V3 = os.path.join(REPO, "configs/experiments/aligned_v3.yml")


def load_raw(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def reroot(raw: dict[str, Any], root: str) -> dict[str, Any]:
    raw = json.loads(json.dumps(raw))
    base = os.path.join(root, "smoke_root" if raw["kind"] == "smoke" else "real_root")
    for k in raw["paths"]:
        raw["paths"][k] = os.path.join(base, k)
    return raw


def make_manifest(path: str, root: str, mutate: Any = None) -> manifest.Manifest:
    raw = reroot(load_raw(path), root)
    if mutate:
        mutate(raw)
    return manifest.parse(raw, path, env={"B": os.path.join(root, "B")})


class FakeSubmitter:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.next_id = 1000

    def submit(self, argv: list[str]) -> str:
        self.calls.append(argv)
        self.next_id += 1
        return str(self.next_id)

    def names(self) -> list[str]:
        return [next(a.split("=", 1)[1] for a in c if a.startswith("--job-name=")) for c in self.calls]


class FakeLocal:
    def __init__(self, output: str = "wandb: Run grid search agent with: wandb agent konradbrg-uni/fanta/abc123\n", rc: int = 0):
        self.output, self.rc, self.calls = output, rc, []

    def run(self, argv: list[str]) -> tuple[int, str]:
        self.calls.append(argv)
        return self.rc, self.output


def runner_for(m: manifest.Manifest, submitter: Any = None, local: Any = None, view: Any = None, out: Any = None, accept: bool = False) -> Runner:
    ctx = graph.make_ctx(m)
    state = State.open(m, ctx.spec_hash, ctx.spec_path, accept_manifest_change=accept, git="deadbeef")
    r = Runner(m, state, submitter or FakeSubmitter(), local or FakeLocal(), out or (lambda s: None), (lambda: view))
    return r


def touch(path: str, text: str = "x") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def finish_jobs(runner: Runner, stage: str, results: dict[str, Any] | None = None) -> None:
    for name, rec in runner.state.jobs.items():
        if rec["stage"] != stage:
            continue
        for o in rec["outputs"]:
            if o.endswith(".json") and results and o in results:
                touch(o, json.dumps(results[o]))
            elif not os.path.exists(o):
                touch(o, "{}" if o.endswith(".json") else "x")
        rec["status"] = "done"
    runner.state.save()
