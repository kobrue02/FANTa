"""Shared fixtures of the experiment-driver tests."""

import os

import pytest

from tests.experiments.helpers import REPO


@pytest.fixture
def root(tmp_path_factory):
    return str(tmp_path_factory.mktemp("w"))


@pytest.fixture
def repo_cwd():
    old = os.getcwd()
    os.chdir(REPO)
    yield
    os.chdir(old)


@pytest.fixture(autouse=True)
def spec_cache_filled(monkeypatch):
    from experiments import graph
    from experiments.slurm.runner import Runner

    real = Runner._run_stage

    def with_cache(self, stage, retry_failed):
        if stage not in graph.GATE_STAGES and self.prereq_error(stage) is None:
            for j in graph.build_stage(self.ctx(dry=False), stage):
                for f in j.needs_files:
                    os.makedirs(os.path.dirname(f), exist_ok=True)
                    open(f, "a").close()
        return real(self, stage, retry_failed)

    monkeypatch.setattr(Runner, "_run_stage", with_cache)
