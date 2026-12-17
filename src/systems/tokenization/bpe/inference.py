"""Loads a BPEModel from its `tokenizers` JSON file."""

from tokenizers import Tokenizer

from systems.tokenization.bpe import model


def load_checkpoint(path: str, device: str = "cpu") -> model.BPEModel:
    # device is ignored; it keeps the signature equal across tokenizers.
    return model.BPEModel(Tokenizer.from_file(path))
