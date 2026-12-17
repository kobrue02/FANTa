"""Loads a ParityBPEModel from its `tokenizers` JSON file."""

from tokenizers import Tokenizer

from systems.tokenization.parity_bpe import model


def load_checkpoint(path: str, device: str = "cpu") -> model.ParityBPEModel:
    # device is ignored; it keeps the signature equal across tokenizers.
    return model.ParityBPEModel(Tokenizer.from_file(path))
