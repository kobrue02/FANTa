"""No test may reach the real Weights & Biases."""

import os

import pytest


os.environ["WANDB_MODE"] = "disabled"


@pytest.fixture(autouse=True)
def _wandb_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_MODE", "disabled")
