"""Span induction for an HFFrontierTokenizer."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from systems.tokenization.hf_frontier import model


def induce_spans(wrapped_tokenizer: "model.HFFrontierTokenizer", byte_seq: str | bytes | bytearray) -> list[bytes]:
    """Splits a str or bytes sequence into byte spans."""
    return wrapped_tokenizer.induce_spans(byte_seq)
