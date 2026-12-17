"""Turns per-byte entropy into BLT's dynamic patch boundaries."""

import torch
import torch.nn.functional as F

from common.utils import bytes_utils

from systems.tokenization.blt import model as blt_model


def _byte_entropies(model: blt_model.EntropyLMTransformer, raw_bytes: bytes, device: str = "cpu") -> torch.Tensor:
    """Returns the predictive entropy (nats) of each byte, without BOS/EOS."""
    ids = [blt_model.BOS_ID] + [b + blt_model.OFFSET for b in raw_bytes] + [blt_model.EOS_ID]
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(tokens).float()
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    entropies = -(probs * log_probs).sum(-1)[0]
    return entropies[1:-1]


def induce_boundaries(
    model: blt_model.EntropyLMTransformer, raw: str | bytes | bytearray | torch.Tensor, device: str = "cpu"
) -> list[int]:
    """Returns a 0/1 boundary action per byte."""
    if isinstance(raw, torch.Tensor):
        raw_bytes = bytes(raw.detach().tolist())
    elif isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
    else:
        raw_bytes = bytes(raw)

    n = len(raw_bytes)
    if n == 0:
        return []
    if n == 1:
        return [1]

    entropies = _byte_entropies(model, raw_bytes, device=device)
    starts = [False] * n
    starts[0] = True
    for i in range(1, n):
        if entropies[i - 1].item() > blt_model.PATCHING_THRESHOLD:
            starts[i] = True

    actions = [0] * n
    for i in range(n - 1):
        if starts[i + 1]:
            actions[i] = 1
    return actions


def induce_spans(model: blt_model.EntropyLMTransformer, raw: str | bytes, device: str = "cpu") -> list[bytes]:
    """Splits one byte sequence into byte-string patches."""
    tensor = bytes_utils.bytes_to_tensor(raw, device="cpu")
    actions = induce_boundaries(model, raw, device=device)
    return bytes_utils.spans_from_boundaries(tensor, actions)
