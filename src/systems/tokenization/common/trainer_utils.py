"""Small utilities shared by the neural span-induction trainers (MANTa, FANTa)."""

import torch

from systems.tokenization.manta.helpers import Device


def pad_batch(tensors: list[torch.Tensor], device: Device) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pads 1-D tensors with zeros and returns (padded [B, T], lengths [B])."""
    lengths = torch.tensor([t.shape[0] for t in tensors], dtype=torch.long, device=device)
    padded = torch.zeros(len(tensors), int(lengths.max().item()), dtype=torch.long, device=device)
    for i, t in enumerate(tensors):
        padded[i, : t.shape[0]] = t
    return padded, lengths
