"""Span induction for a trained ParityBPEModel."""

from systems.tokenization.parity_bpe import model as parity_bpe_model


def induce_spans(model: parity_bpe_model.ParityBPEModel, byte_seq: str | bytes) -> list[bytes]:
    """Splits a str or bytes sequence into byte spans."""
    return model.encode_spans(byte_seq)
