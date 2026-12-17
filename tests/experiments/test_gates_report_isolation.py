"""The sweep gate picks the best trial."""

import pytest

from experiments import gates
from tests.experiments.helpers import SMOKE, make_manifest, runner_for


@pytest.fixture(autouse=True)
def _cwd(repo_cwd):
    yield


def test_sweep_gate_picks_best_trial_and_enforces_min_trials(root):
    m = make_manifest(SMOKE, root)
    r = runner_for(m)
    runs = [{"name": f"t{i}", "config": {"lambda-fair": 0.5 + i, "lambda_rate": 2.0, "target_rate_anchor": 6.0 + i}, "objective": 1.0 - i / 10, "state": "finished"} for i in range(4)]
    runs.append({"name": "running", "config": {}, "objective": None, "state": "running"})
    r.state.decide("sweep", {"path": "e/p/id"})
    dec, text = gates.decide_sweep(m, r.state, fetch=lambda path, obj: runs)
    assert dec["trial"] == "t3" and dec["weights"] == {"lambda_fair": 3.5, "lambda_rate": 2.0, "target_rate_anchor": 9.0} and dec["n_trials"] == 4 and "t3" in text
    with pytest.raises(gates.GateError, match="need 2"):
        gates.decide_sweep(m, r.state, fetch=lambda p, o: runs[:1])
    manual = gates.decide_sweep(m, r.state, manual={"lambda_fair": 1, "lambda_rate": 2, "target_rate_anchor": 3})[0]
    assert manual["source"] == "manual"
    with pytest.raises(gates.GateError, match="exactly"):
        gates.decide_sweep(m, r.state, manual={"lambda_fair": 1})
