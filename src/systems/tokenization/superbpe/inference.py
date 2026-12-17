"""Loads a trained SuperBPEModel checkpoint."""

import torch

from systems.tokenization.superbpe import model


def load_checkpoint(path: str, device: str = "cpu") -> model.SuperBPEModel:
    # device is ignored by the model; it keeps the signature equal across tokenizers.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return model.SuperBPEModel(
        merges=ckpt["merges"],
        id_to_bytes=ckpt["id_to_bytes"],
        num_stage1_merges=ckpt["num_stage1_merges"],
    )
