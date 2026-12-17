"""The OOV decoder trains and resumes on CPU."""

import torch

from systems.pretraining.oov import train as train_oov
from tests.pretraining.oov.helpers import _cfg, oov_shards  # noqa: F401,F811


def test_resume_lands_on_the_same_weights(oov_shards, tmp_path):  # noqa: F811
    shard_dir, vocab_json = oov_shards
    train_oov.train_oov(_cfg(shard_dir, vocab_json, tmp_path / "full"))
    train_oov.train_oov(_cfg(shard_dir, vocab_json, tmp_path / "resumed", resume_from=str(tmp_path / "full" / "step_12.pt")))
    a = torch.load(tmp_path / "full" / "final.pt", weights_only=False)["model_state_dict"]
    b = torch.load(tmp_path / "resumed" / "final.pt", weights_only=False)["model_state_dict"]
    assert a.keys() == b.keys()
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
