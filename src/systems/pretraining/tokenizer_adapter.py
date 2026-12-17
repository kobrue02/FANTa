"""Unified encode/decode interface over the systems/ tokenizers, for data_prep.py and train.py."""

import json
import zlib
from collections.abc import Callable
from typing import Any

from common.utils import bytes_utils, vocab

_NATIVE_SYSTEMS = {"bpe", "superbpe", "parity_bpe"}
_SPAN_SYSTEMS = {"manta", "fanta"}
ALL_SYSTEMS = sorted(_NATIVE_SYSTEMS | _SPAN_SYSTEMS)


def _load_model(system: str, checkpoint_path: str, device: str) -> Any:
    if system == "bpe":
        from systems.tokenization.bpe import inference

        return inference.load_checkpoint(checkpoint_path, device=device)
    if system == "parity_bpe":
        from systems.tokenization.parity_bpe import inference  # type: ignore[no-redef]

        return inference.load_checkpoint(checkpoint_path, device=device)
    if system == "superbpe":
        from systems.tokenization.superbpe import inference  # type: ignore[no-redef]

        return inference.load_checkpoint(checkpoint_path, device=device)
    if system == "manta":
        from systems.tokenization.manta import inference  # type: ignore[no-redef]

        return inference.load_checkpoint(checkpoint_path, device=device)
    if system == "fanta":
        from systems.tokenization.fanta import inference  # type: ignore[no-redef]

        return inference.load_checkpoint(checkpoint_path, device=device)
    raise ValueError(f"unknown system {system!r}; expected one of {ALL_SYSTEMS}")


def _build_induce_fn(system: str, model: Any, device: str) -> Callable[[bytes, str | None], list[bytes]]:
    """Return the system's span induction as a (raw_bytes, lang) -> spans function."""
    if system == "manta":
        from systems.tokenization.manta import induction
    elif system == "fanta":
        from systems.tokenization.fanta import induction  # type: ignore[no-redef]
    else:
        raise ValueError(f"{system!r} is not a span-family system")

    def induce(raw: bytes, lang: str | None) -> list[bytes]:
        return induction.induce_spans(model, raw, device)

    return induce


def _build_induce_batch_fn(
    system: str, model: Any, device: str
) -> Callable[[list[bytes], list[str | None]], list[list[bytes]]] | None:
    """Return the batched span induction, or None for systems without one."""
    if system in ("manta", "fanta"):
        from systems.tokenization.manta import induction

        def induce_batch(raws: list[bytes], langs: list[str | None]) -> list[list[bytes]]:
            return induction.induce_spans_batch(model, raws, device)  # type: ignore[arg-type]

        return induce_batch
    return None


class TokenizerAdapter:
    """Encode text to ids and decode ids to bytes for one system, lossily for hashed spans; construct via load."""

    def __init__(
        self,
        system: str,
        model: Any,
        id_to_bytes: list[bytes],
        span_to_id: dict[bytes, int] | None,
        device: str,
        num_hash_buckets: int = 0,
        oov_bytes_cap: int = 0,
    ) -> None:
        self.system = system
        self.model = model
        self.device = device
        self._id_to_bytes = id_to_bytes  # index == id; excludes eos
        self._span_to_id = span_to_id  # None for native systems
        self._num_hash_buckets = num_hash_buckets  # 0 = native or disabled
        # >0 enables OOV mode: every OOV span maps to id _hash_base, in pieces of at most this many bytes.
        self.oov_bytes_cap = oov_bytes_cap
        if oov_bytes_cap and num_hash_buckets != 1:
            raise ValueError("oov_bytes_cap needs num_hash_buckets == 1 (the single OOV id)")
        if oov_bytes_cap and not 0 < oov_bytes_cap <= 255:
            raise ValueError("oov_bytes_cap must be in 1..255 (lengths are stored as uint8)")
        self._hash_base = 256 + len(span_to_id) if span_to_id else 0
        self.eos_id = len(id_to_bytes)
        self.vocab_size = len(id_to_bytes) + 1
        self._induce_fn = (
            _build_induce_fn(system, model, device) if system in _SPAN_SYSTEMS else None
        )
        self._induce_batch_fn = (
            _build_induce_batch_fn(system, model, device) if system in _SPAN_SYSTEMS else None
        )

    @classmethod
    def load(
        cls,
        system: str,
        checkpoint_path: str,
        vocab_json_path: str | None = None,
        device: str = "cpu",
        num_hash_buckets: int = 0,
        oov_bytes_cap: int = 0,
    ) -> "TokenizerAdapter":
        if system not in ALL_SYSTEMS:
            raise ValueError(f"unknown system {system!r}; expected one of {ALL_SYSTEMS}")
        model = _load_model(system, checkpoint_path, device)

        if system in _NATIVE_SYSTEMS:
            id_to_bytes = cls._native_id_to_bytes(system, model)
            return cls(system, model, id_to_bytes, span_to_id=None, device=device)

        if vocab_json_path is None:
            raise ValueError(
                f"{system!r} is a span-family system and needs its saved "
                "vocab.json (--vocab-out at training time) to build a "
                "complete id space."
            )
        id_to_bytes, span_to_id = cls._span_id_space(vocab_json_path, num_hash_buckets)
        return cls(
            system, model, id_to_bytes, span_to_id, device=device,
            num_hash_buckets=num_hash_buckets, oov_bytes_cap=oov_bytes_cap,
        )

    @staticmethod
    def _native_id_to_bytes(system: str, model: Any) -> list[bytes]:
        if system == "superbpe":
            return [model.id_to_bytes[i] for i in range(len(model.id_to_bytes))]
        # Invert the byte-to-unicode mapping of each id's token string.
        tok = model.tokenizer
        return [
            vocab.token_to_bytes(tok.id_to_token(i)) for i in range(tok.get_vocab_size())
        ]

    @staticmethod
    def _span_id_space(
        vocab_json_path: str, num_hash_buckets: int = 0
    ) -> tuple[list[bytes], dict[bytes, int]]:
        with open(vocab_json_path, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)  # {token: rank}, rank 0 = most frequent
        # Multi-byte spans in rank order; single bytes already cover 0-255.
        by_rank = sorted(raw_vocab.items(), key=lambda kv: kv[1])
        spans_by_rank = (vocab.token_to_bytes(tok_str) for tok_str, _ in by_rank)
        multi_byte_spans = [span for span in spans_by_rank if len(span) > 1]
        id_to_bytes = (
            [bytes([i]) for i in range(256)]
            + multi_byte_spans
            # Placeholders for the hash range, without which vocab_size is under-counted.
            + [b""] * num_hash_buckets
        )
        span_to_id = {span: 256 + i for i, span in enumerate(multi_byte_spans)}
        return id_to_bytes, span_to_id

    def _spans_to_ids(self, spans: list[bytes]) -> list[int]:
        """Map spans to ids, hashing (crc32) or splitting into bytes any span not in the vocab."""
        ids = []
        for span in spans:
            tid = self._span_to_id.get(span)  # type: ignore[union-attr]
            if tid is not None:
                ids.append(tid)
            elif self._num_hash_buckets:
                ids.append(self._hash_base + zlib.crc32(span) % self._num_hash_buckets)
            else:
                ids.extend(span)  # each byte is its own id
        return ids

    def _spans_to_ids_oov(self, spans: list[bytes]) -> tuple[list[int], list[bytes]]:
        """OOV mode: return (ids, bytes of each OOV id), splitting long spans into pieces of at most oov_bytes_cap."""
        ids: list[int] = []
        oov: list[bytes] = []
        cap = self.oov_bytes_cap
        for span in spans:
            if len(span) == 1:
                ids.append(span[0])
                continue
            tid = self._span_to_id.get(span)  # type: ignore[union-attr]
            if tid is not None:
                ids.append(tid)
                continue
            for i in range(0, len(span), cap):
                piece = span[i : i + cap]
                if len(piece) == 1:
                    ids.append(piece[0])
                else:
                    ids.append(self._hash_base)
                    oov.append(piece)
        return ids, oov

    def encode_batch_with_oov(
        self, texts: list[str | bytes], langs: list[str | None] | None = None
    ) -> list[tuple[list[int], list[bytes]]]:
        """Encode each text into (ids, OOV span bytes) in OOV mode."""
        if not self.oov_bytes_cap:
            raise ValueError("encode_batch_with_oov needs an adapter loaded with oov_bytes_cap > 0")
        langs = list(langs) if langs is not None else [None] * len(texts)
        raws = [bytes_utils.to_bytes(t) for t in texts]
        if self._induce_batch_fn is not None:
            spans_list = self._induce_batch_fn(raws, langs)
        else:
            spans_list = [self._induce_fn(r, l) for r, l in zip(raws, langs)]  # type: ignore[misc]
        return [self._spans_to_ids_oov(spans) for spans in spans_list]

    def encode(self, text: str | bytes, lang: str | None = None) -> list[int]:
        raw = bytes_utils.to_bytes(text)
        if self.system in ("bpe", "parity_bpe"):
            return self.model.tokenizer.encode(
                raw.decode("utf-8", errors="replace"), add_special_tokens=False
            ).ids
        if self.system == "superbpe":
            return self.model.encode_ids(raw)

        spans = self._induce_fn(raw, lang)  # type: ignore[misc]
        return self._spans_to_ids(spans)

    def encode_batch(
        self, texts: list[str | bytes], langs: list[str | None] | None = None
    ) -> list[list[int]]:
        """Batched encode(), using one model call where the system supports it."""
        langs = list(langs) if langs is not None else [None] * len(texts)
        if self._induce_batch_fn is None:
            return [self.encode(t, lang=l) for t, l in zip(texts, langs)]
        raws = [bytes_utils.to_bytes(t) for t in texts]
        spans_list = self._induce_batch_fn(raws, langs)
        return [self._spans_to_ids(spans) for spans in spans_list]

    def decode(self, ids: list[int]) -> bytes:
        return b"".join(
            self._id_to_bytes[i] if i < len(self._id_to_bytes) else b""
            for i in ids
            if i != self.eos_id
        )
