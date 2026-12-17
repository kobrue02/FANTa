"""Pretraining trains, checkpoints and resumes on tiny shards."""

import dataclasses
import os

import pytest
import torch

from systems.pretraining.data_prep import prep_dataset
from systems.pretraining.train import TrainConfig, train
from systems.tokenization.bpe.model import fit_bpe


@pytest.fixture
def bpe_checkpoint(tmp_path):
    sentences = [
        "the quick brown fox jumps over the lazy dog",
        "a small tokenizer trained only for this test",
        "held out validation should never leak into training samples",
    ]
    model = fit_bpe(sentences, vocab_size=300)
    path = tmp_path / "bpe_checkpoint.json"
    model.tokenizer.save(str(path))
    return str(path)


@pytest.fixture
def tiny_shard_dir(tmp_path, bpe_checkpoint):
    out_dir = tmp_path / "shards"
    prep_dataset(
        dataset_name="synthetic",
        system="bpe",
        checkpoint_path=bpe_checkpoint,
        output_dir=str(out_dir),
        max_docs=400,
        dedup=False,
        shard_size=200,
        encode_batch_size=8,
        bucket_pool_multiplier=1,
    )
    return str(out_dir)


def test_end_to_end_training_run_with_validation_and_grad_accum(tiny_shard_dir, tmp_path):
    cfg = TrainConfig(
        model_size="tiny",
        shard_dir=tiny_shard_dir,
        seq_len=16,
        per_device_batch_size=4,
        grad_accum_steps=2,
        total_steps=6,
        val_fraction=0.5,
        eval_interval=2,
        eval_iters=2,
        log_steps=1,
        save_steps=3,
        keep_last_n_checkpoints=1,
        output_dir=str(tmp_path / "out"),
        device="cpu",
        dtype="float32",
        num_workers=0,
    )

    train(cfg)

    assert os.path.exists(os.path.join(cfg.output_dir, "final.pt"))
    ckpt = torch.load(os.path.join(cfg.output_dir, "final.pt"), weights_only=False)
    assert ckpt["step"] == cfg.total_steps

    cfg_resumed = dataclasses.replace(
        cfg, total_steps=cfg.total_steps + 4, resume_from=os.path.join(cfg.output_dir, "final.pt")
    )
    train(cfg_resumed)
