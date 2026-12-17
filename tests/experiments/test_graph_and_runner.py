"""The runner waits for stages and stops at undecided gates."""

import os

import pytest
import yaml

from experiments import cli
from experiments.slurm.runner import StageBlocked
from tests.experiments import helpers as H
from tests.experiments.helpers import FakeLocal, FakeSubmitter, SMOKE, make_manifest, runner_for


@pytest.fixture(autouse=True)
def _cwd(repo_cwd):
    yield


def test_auto_gates_wait_decide_and_continue(root):
    m = make_manifest(SMOKE, root)
    sub = FakeSubmitter()
    r = runner_for(m, sub)
    r.run_stage("0a_sweep")
    sleeps = []

    def sleeper(s):
        sleeps.append(s)
        H.finish_jobs(r, "0a_sweep")

    r.sleep = sleeper
    r.wait_stage("0a_sweep", 5, 100)
    assert sleeps == [5]
    with pytest.raises(StageBlocked, match="not done after"):
        runner_for(make_manifest(SMOKE, root + "x"), sub).wait_stage("0a_sweep", 1, 0)


def test_stop_at_gate_prints_the_decide_commands(root):
    raw = H.reroot(H.load_raw(SMOKE), root)
    raw["env_defaults"] = {"B": os.path.join(root, "B")}
    path = os.path.join(root, "s.yml")
    open(path, "w").write(yaml.safe_dump(raw))
    lines: list[str] = []
    rc = cli.main(["run", "--manifest", path, "--from", "0a_sweep"], submitter=FakeSubmitter(), local=FakeLocal(), out=lines.append)
    assert rc == 3 and any("STOP at gate G0a_i" in ln and "decide --manifest" in ln for ln in lines)
    assert any("stage 0a_sweep: submitted 4" in ln for ln in lines)
