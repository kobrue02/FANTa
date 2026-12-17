"""Gate G1 blocks stage 2, and submit_lines resumes after a failed submission."""

import json
import os

import pytest

from experiments import gates, graph
from experiments.slurm import submit_lines
from experiments.slurm.runner import StageBlocked
from tests.experiments import helpers as H
from tests.experiments.helpers import SMOKE, make_manifest, runner_for


@pytest.fixture(autouse=True)
def _cwd(repo_cwd):
    yield


def merge_meta(r, stage="0b", total=2_000_000):
    out = {}
    for rec in r.state.jobs.values():
        for o in rec["outputs"]:
            if o.endswith("final/shards_meta.json"):
                out[o] = {"total_tokens": total, "schema_version": 2, "spec": {"name": "x", "hash": "0" * 64}, "tokenizer": {}}
    return out


def ready_for_stage1(root, mutate=None):
    m = make_manifest(SMOKE, root, mutate)
    r = runner_for(m)
    r.state.decide("G0a_i", {"weights": {"lambda_fair": 1.0, "lambda_rate": 2.0, "target_rate_anchor": 6.0}})
    r.run_stage("0a_grid")
    H.finish_jobs(r, "0a_grid")
    r.state.decide("G0a", {"keep": [{"candidate": "m3_a0.5", "run": "m3_a0.5_s0"}, {"candidate": "m3_curr", "run": "m3_curr_s0"}]})
    r.run_stage("0b")
    H.finish_jobs(r, "0b", merge_meta(r))
    r.state.decide("G0b", {"promote": [{"candidate": "m3_a0.5", "run": "m3_a0.5_s0"}, {"candidate": "m3_curr", "run": "m3_curr_s0"}]})
    return m, r


def test_stage_two_waits_for_gate_g1_and_refuses_a_placeholder_ablation(root):
    assert graph.STAGES[-2:] == ("G1", "2") and graph.GATE_STAGES["G1"] == "1"
    m, r = ready_for_stage1(root, lambda raw: raw["confirm"]["ablation"].update(placeholder=True))
    r.run_stage("1")
    H.finish_jobs(r, "1")
    with pytest.raises(StageBlocked, match="gate G1 is not decided"):
        r.run_stage("2")
    dec, table = gates.decide_confirm(m, r.state, allow_partial=True)
    assert dec["fanta_rank"] == 1 and "PLACEHOLDER" in table and dec["ablation"]["placeholder"] is True
    gates.apply_decision(m, r.state, "G1", dec, table, False)
    with pytest.raises(StageBlocked, match="PLACEHOLDER"):
        r.run_stage("2")
    dec2, _ = gates.decide_confirm(m, r.state, rank=2, ablation_label="oov_weight_zero", ablation_override={"oov_weight": 0.0}, allow_partial=True)
    assert dec2["fanta"] == "m3_curr" and dec2["ablation"]["placeholder"] is False and dec2["ablation"]["config_overrides"] == {"oov_weight": 0.0}
    gates.apply_decision(m, r.state, "G1", dec2, "t", False)
    res = r.run_stage("2")
    names = " ".join(res["submitted"])
    assert "2.m3_curr.decoder.s1.train" in names and "abl_oov_weight_zero" in names and "m3_a0.5" not in names
    cfg = H.load_raw(os.path.join(m.path_of("state_root"), "run", "configs", "pretrain_m3_curr.decoder_abl_oov_weight_zero.s0.yml"))
    assert cfg["oov_weight"] == 0.0
    m2, r2 = ready_for_stage1(root + "p", lambda raw: raw["confirm"]["ablation"].update(placeholder=True))
    r2.run_stage("1")
    H.finish_jobs(r2, "1")
    dec3, t3 = gates.decide_confirm(m2, r2.state, accept_placeholders=True, allow_partial=True)
    gates.apply_decision(m2, r2.state, "G1", dec3, t3, False)
    assert r2.prereq_error("2") is None


def make_script(tmp_path, n=3):
    lines = [f"sbatch --partition=x job.sh --dataset d{i} --output-dir {tmp_path}/out/job_{i:03d} --run-name r{i}" for i in range(n)]
    p = tmp_path / "prep.sh"
    p.write_text("#!/bin/bash\n# generated\n" + "\n".join(lines) + "\n")
    return str(p), str(tmp_path / "prep.sh.done")


def test_submit_lines_aborts_on_the_first_failure_records_ids_and_resumes(tmp_path):
    script, marker = make_script(tmp_path)
    calls = []

    def flaky(argv):
        calls.append(argv)
        if len(calls) == 2:
            raise RuntimeError("QOS rejected")
        return str(100 + len(calls))

    with pytest.raises(RuntimeError, match="QOS"):
        submit_lines.submit_all(script, marker, flaky, active=set())
    assert not os.path.exists(marker) and list(json.load(open(script + ".submitted.json")).values()) == ["101"]
    assert all("--parsable" in c for c in calls)
    calls.clear()
    counts = submit_lines.submit_all(script, marker, lambda argv: calls.append(argv) or "200", active={"101"})
    assert counts == {"submitted": 2, "finished": 0, "queued": 1} and os.path.exists(marker)
    for i in range(3):
        H.touch(f"{tmp_path}/out/job_{i:03d}/shards_meta.json", "{}")
    calls.clear()
    assert submit_lines.submit_all(script, marker, lambda argv: calls.append(argv) or "1", active=set())["finished"] == 3 and not calls
