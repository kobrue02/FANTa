"""Loads a trained MantaModel checkpoint."""

import torch

from systems.tokenization.manta import model as manta_model
from systems.tokenization.manta.helpers import Device


def load_checkpoint(path: str, device: Device = "cpu") -> manta_model.MantaModel:
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = manta_model.MantaModel(
        dim=cfg["dim"],
        window=cfg["window"],
        num_frontier_layers=cfg["num_frontier_layers"],
        num_frontier_heads=cfg["num_frontier_heads"],
        block_hidden_size=cfg["block_hidden_size"],
        num_block_layers=cfg["num_block_layers"],
        max_extra_sigma=cfg["max_extra_sigma"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
