"""Turns MANTa's soft assignment matrix into token boundaries by argmax (our own choice, not the paper's)."""

import torch

from common.utils import bytes_utils
from systems.tokenization.manta import model as manta_model
from systems.tokenization.manta.helpers import Device


def _to_tensor(byte_seq: str | bytes | torch.Tensor, device: Device = "cpu") -> torch.Tensor:
    """Converts str or bytes to a tensor, or moves a tensor to device."""
    if torch.is_tensor(byte_seq):
        return byte_seq.to(device)  # type: ignore[union-attr]
    return bytes_utils.bytes_to_tensor(byte_seq, device)


def boundaries_from_assignment(assignment: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    """Returns 0/1 boundary actions per row from an assignment matrix."""
    block_idx = assignment.argmax(dim=-1)  # (B, T)
    results = []
    for i in range(assignment.shape[0]):
        L = int(lengths[i].item())
        idx = block_idx[i, :L].tolist()
        actions = [0] * L
        for t in range(1, L):
            if idx[t] > idx[t - 1]:
                actions[t - 1] = 1
        results.append(actions)
    return results


@torch.no_grad()
def induce_boundaries_batch(
    model: manta_model.MantaModel, byte_seqs: list[str | bytes | torch.Tensor], device: Device = "cpu"
) -> list[list[int]]:
    """Returns the boundary actions of each sequence from one padded forward pass."""
    tensors = [_to_tensor(s, device) for s in byte_seqs]
    non_empty_idx = [i for i, t in enumerate(tensors) if t.shape[0] > 0]
    results: list[list[int]] = [[] for _ in tensors]
    if not non_empty_idx:
        return results

    non_empty_tensors = [tensors[i] for i in non_empty_idx]
    lengths = torch.tensor(
        [t.shape[0] for t in non_empty_tensors], dtype=torch.long, device=device
    )
    T = int(lengths.max().item())
    B = len(non_empty_tensors)
    padded = torch.zeros(B, T, dtype=torch.long, device=device)
    for i, t in enumerate(non_empty_tensors):
        padded[i, : t.shape[0]] = t

    was_training = model.training
    model.eval()
    output = model(padded, lengths)
    model.train(was_training)
    non_empty_boundaries = boundaries_from_assignment(output.assignment, lengths)
    for idx, boundaries in zip(non_empty_idx, non_empty_boundaries):
        results[idx] = boundaries
    return results


def induce_boundaries(
    model: manta_model.MantaModel, byte_seq: str | bytes | torch.Tensor, device: Device = "cpu"
) -> list[int]:
    """Boundary actions of a single sequence."""
    return induce_boundaries_batch(model, [byte_seq], device=device)[0]


def induce_spans(model: manta_model.MantaModel, byte_seq: str | bytes | torch.Tensor, device: Device = "cpu") -> list[bytes]:
    """Splits one byte sequence into byte-string spans."""
    tensor = _to_tensor(byte_seq, device)
    actions = induce_boundaries(model, tensor, device=device)
    return bytes_utils.spans_from_boundaries(tensor, actions)


def induce_spans_batch(
    model: manta_model.MantaModel, byte_seqs: list[str | bytes | torch.Tensor], device: Device = "cpu"
) -> list[list[bytes]]:
    """Splits several sequences with one forward pass."""
    tensors = [_to_tensor(s, device) for s in byte_seqs]
    actions_list = induce_boundaries_batch(model, tensors, device=device)
    return [bytes_utils.spans_from_boundaries(t, a) for t, a in zip(tensors, actions_list)]
