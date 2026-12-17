"""Span induction for a trained BPEModel."""

from systems.tokenization.bpe import model as bpe_model


def induce_spans(model: bpe_model.BPEModel, byte_seq: str | bytes) -> list[bytes]:
    """Splits a str or bytes sequence into byte spans."""
    return model.encode_spans(byte_seq)
