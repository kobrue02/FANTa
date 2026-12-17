"""Every command and config the driver emits parses with the target module's real argparse parser."""

import os

import pytest

from experiments import graph
from experiments.slurm.runner import synthetic_meta
from tests.experiments import cli_check as cc
from tests.experiments.helpers import REAL, REPO, SMOKE, V2, V3, make_manifest


@pytest.fixture(scope="module", autouse=True)
def _repo_cwd():
    old = os.getcwd()
    os.chdir(REPO)
    yield
    os.chdir(old)


@pytest.fixture(params=[REAL, SMOKE, V2, V3], ids=["real", "smoke", "v2", "v3"])
def built(request, tmp_path_factory):
    m = make_manifest(request.param, str(tmp_path_factory.mktemp("x")))
    ctx = graph.make_ctx(m)
    ctx.meta_reader = synthetic_meta
    jobs = {st: graph.build_stage(ctx, st) for st in graph.BUILDERS}
    for path, text in ctx.files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    return m, ctx, jobs


def test_every_emitted_command_parses_with_the_real_parser(built, monkeypatch):
    m, ctx, jobs = built
    cache: dict = {}
    n = 0
    for stage, js in jobs.items():
        for j in js:
            for c in j.commands:
                if c[0] in ("bash", "wandb") or c[0] == "jobs/train_tokenizer/fanta_sweep_agent.sh":
                    continue
                cc.check_argv(c, monkeypatch, cache)
                n += 1
    assert n > 50
