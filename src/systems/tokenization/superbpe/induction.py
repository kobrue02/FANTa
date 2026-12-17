"""Span induction for a trained SuperBPEModel."""

from systems.tokenization.superbpe import model as superbpe_model


def induce_spans(model: superbpe_model.SuperBPEModel, byte_seq: str | bytes) -> list[bytes]:
    """Splits a str or bytes sequence into byte spans."""
    return model.encode_spans(byte_seq)
