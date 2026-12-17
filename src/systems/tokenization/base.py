"""Base config and trainer shared by the tokenizer systems."""

import dataclasses
from abc import ABC, abstractmethod
from typing import Any

from common.data.sources.corpora import Group
from common.utils.vocab import TokenFreqByLang, VocabEntries


@dataclasses.dataclass
class BaseTokenizerConfig:
    vocab_size: int = 384  # size of the harvested vocabulary
    output_dir: str = ""  # "" disables saving
    use_wandb: bool = False
    wandb_project: str = "tokenizer"
    run_name: str = ""


class BaseTokenizerTrainer(ABC):
    """Base trainer: call train(), then read .model, .token_freq and .vocab."""

    def __init__(
        self, args: BaseTokenizerConfig, train_groups: list[Group], eval_groups: list[Group] | None = None
    ) -> None:
        self.args = args
        self.train_groups = train_groups
        self.eval_groups = eval_groups
        self.model: Any = None
        self.token_freq: TokenFreqByLang | None = None
        self.vocab: VocabEntries | None = None

    @abstractmethod
    def train(self) -> tuple[Any, TokenFreqByLang, VocabEntries]:
        """Fits the tokenizer and returns (model, token_freq, vocab)."""
