"""Stand-in held-out word list for synthetic morphology gold."""

import hashlib

import pytest

from systems.tokenization.fanta import morph_loss


class _Fifth:
    def __init__(self, lang: str) -> None:
        self.lang = lang

    def __contains__(self, word: str) -> bool:
        return int.from_bytes(hashlib.sha1(f"{self.lang}\x00{word}".encode("utf-8")).digest()[:8], "big") / 2**64 < 0.2


class _EveryLanguage(dict):
    def __contains__(self, lang: object) -> bool:
        return True

    def __getitem__(self, lang: str) -> _Fifth:
        return _Fifth(lang)


@pytest.fixture(autouse=True)
def synthetic_heldout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(morph_loss, "heldout_words", lambda: _EveryLanguage())
