"""Byte-level BPE baseline built on HuggingFace's `tokenizers` library."""

from collections.abc import Iterable

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from common.utils import bytes_utils, vocab


def fit_bpe(sentences: Iterable[str | bytes], vocab_size: int) -> "BPEModel":
    """Trains a BPE tokenizer on sentences of all languages mixed."""
    tokenizer = Tokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    # The full byte alphabet is needed, else the tokenizer silently drops bytes unseen in training.
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=0, show_progress=False, initial_alphabet=ByteLevel.alphabet())
    tokenizer.train_from_iterator((bytes_utils.to_str(s) for s in sentences), trainer=trainer)
    return BPEModel(tokenizer)


class BPEModel:
    """Wrapper around a trained `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def num_parameters(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode_spans(self, raw: str | bytes) -> list[bytes]:
        """Splits a str or bytes sequence into byte spans."""
        encoding = self.tokenizer.encode(bytes_utils.to_str(raw), add_special_tokens=False)
        return [vocab.token_to_bytes(tok) for tok in encoding.tokens]
