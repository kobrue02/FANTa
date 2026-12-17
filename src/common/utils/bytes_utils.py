"""Byte, tensor and span helpers shared by every tokenizer."""

import torch

from common.utils import utf8_snap


def to_str(text: str | bytes) -> str:
    """Return text as str, replacing invalid UTF-8 because the HF `tokenizers` Rust core would crash on it."""
    return text if isinstance(text, str) else bytes(text).decode("utf-8", errors="replace")


def to_bytes(text: str | bytes) -> bytes:
    """Return text as UTF-8 bytes."""
    return text.encode("utf-8") if isinstance(text, str) else bytes(text)


def bytes_to_tensor(b: str | bytes, device: str = "cpu") -> torch.Tensor:
    if isinstance(b, str):
        b = b.encode("utf-8")
    return torch.tensor(list(b), dtype=torch.long, device=device)


def truncate_to_max_bytes(text: str | bytes, max_bytes: int | None) -> tuple[str | bytes, bool]:
    """Truncate by byte length (bounds the O(T^2) attention cost) and return (text, truncated)."""
    if not max_bytes:
        return text, False
    if isinstance(text, str):
        encoded = text.encode("utf-8")
        if len(encoded) <= max_bytes:
            return text, False
        return encoded[:max_bytes].decode("utf-8", errors="ignore"), True
    if len(text) <= max_bytes:
        return text, False
    return text[:max_bytes], True


def spans_from_boundaries(byte_seq: bytes | torch.Tensor, actions: list[int]) -> list[bytes]:
    """Return the byte spans for boundary decisions, where a 1 in `actions` ends a span."""
    if isinstance(byte_seq, torch.Tensor):
        # One device sync for the whole sequence, not one per span.
        byte_seq = byte_seq.detach().tolist()
    spans = []
    start = 0
    last = len(actions) - 1
    for t, action in enumerate(actions):
        if action == 1 or t == last:
            spans.append(bytes(byte_seq[start : t + 1]))
            start = t + 1
    if utf8_snap.enabled():  # FANTA_SNAP_TO_CHARS=1: no span boundary inside a UTF-8 character
        spans = utf8_snap.snap_spans(spans)
    return spans
