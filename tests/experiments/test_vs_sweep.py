"""The opt-in vs_sweep stage can be selected and validated from the CLI."""

import os

import pytest
import yaml

from experiments import cli, graph
from tests.experiments import helpers as H
from tests.experiments.helpers import REPO, SMOKE


EXAMPLE = os.path.join(REPO, "configs/experiments/vs_sweep_example.yml")


@pytest.fixture(autouse=True)
def _cwd(repo_cwd):
    yield


def block(**over):
    with open(EXAMPLE) as f:
        b = yaml.safe_load(f)["vs_sweep"]
    b.update(over)
    return b


def enable(**over):
    def mutate(raw):
        raw["vs_sweep"] = block(**over)
    return mutate


def write_manifest(root, mutate):
    raw = H.reroot(H.load_raw(SMOKE), root)
    mutate(raw)
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "m.yml")
    with open(path, "w") as f:
        yaml.safe_dump(raw, f)
    return path


def test_cli_stage_selection_and_validate(root):
    off, on = write_manifest(os.path.join(root, "a"), lambda r: None), write_manifest(os.path.join(root, "b"), enable())
    ns = lambda **k: type("A", (), {"stage": None, "only": None, "from_stage": None, **k})()  # noqa: E731
    m_on, m_off = H.make_manifest(SMOKE, os.path.join(root, "c"), enable()), H.make_manifest(SMOKE, os.path.join(root, "d"))
    assert cli.select_stages(ns(), m_off) == list(graph.STAGES) == cli.select_stages(ns())
    assert "vs_sweep" in cli.select_stages(ns(), m_on) and cli.select_stages(ns(from_stage="G0b"), m_on)[:2] == ["G0b", "vs_sweep"]
    assert cli.select_stages(ns(stage="vs_sweep"), m_on) == ["vs_sweep"]
    with pytest.raises(SystemExit, match="unknown stage"):
        cli.select_stages(ns(stage="vs_sweep"), m_off)
    out: list[str] = []
    assert cli.main(["validate", "--manifest", on], out=out.append) == 0 and "vs_sweep=3" in out[0]
    out = []
    assert cli.main(["validate", "--manifest", off], out=out.append) == 0 and "vs_sweep" not in out[0]
    plan: list[str] = []
    assert cli.main(["run", "--manifest", on, "--dry-run", "--stage", "vs_sweep"], out=plan.append) == 0 and "=== stage vs_sweep: 3 job(s)" in plan[0]
