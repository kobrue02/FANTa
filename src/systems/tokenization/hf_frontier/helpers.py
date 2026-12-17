"""Byte-span extraction for HuggingFace tokenizers, one function per method."""

import re
from dataclasses import dataclass

import tiktoken
from transformers import PreTrainedTokenizerBase

from common.utils import vocab

BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

TIKTOKEN_PREFIX = "tiktoken:"

# An [UNK] is charged its UTF-8 byte count ("bytes") or counted as one span ("span").
UNK_POLICIES = ("bytes", "span")

DEFAULT_UNK_POLICY = "bytes"


@dataclass
class UnkStats:
    """Counts of the bytes and tokens covered by the unknown token."""

    tokens: int = 0
    tokens_unk: int = 0
    bytes: int = 0
    bytes_unk: int = 0

    def reset(self) -> None:
        self.tokens = self.tokens_unk = self.bytes = self.bytes_unk = 0

    def add(self, other: "UnkStats") -> None:
        self.tokens += other.tokens
        self.tokens_unk += other.tokens_unk
        self.bytes += other.bytes
        self.bytes_unk += other.bytes_unk


# Mixes ASCII, accented Latin, CJK and emoji to catch splits inside characters.
CANARY_TEXT = "The quick brown fox jumps über den Zaun. 你好世界 🎉"


def token_to_bytes_gpt2(tok_str: str) -> bytes:
    # A literal space is a raw space byte in byte-level vocabularies that keep it.
    return bytes(ord(ch) if ch == " " else vocab.UNICODE_TO_BYTE[ch] for ch in tok_str)


def spans_via_byte_level(tokenizer: PreTrainedTokenizerBase, text: str) -> list[bytes]:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return [token_to_bytes_gpt2(t) for t in tokens]


def spans_via_tiktoken(encoding: tiktoken.Encoding, text: str) -> list[bytes]:
    # disallowed_special=() stops tiktoken raising on text like "<|endoftext|>".
    ids = encoding.encode(text, disallowed_special=())
    return [encoding.decode_single_token_bytes(i) for i in ids]


def load_tiktoken(encoding_name: str) -> tiktoken.Encoding:
    valid = tiktoken.list_encoding_names()
    if encoding_name not in valid:
        raise ValueError(f"{encoding_name!r} is not a tiktoken encoding; choose from {valid}")
    encoding = tiktoken.get_encoding(encoding_name)
    spans = spans_via_tiktoken(encoding, CANARY_TEXT)
    if b"".join(spans) != CANARY_TEXT.encode("utf-8"):
        raise ValueError(f"tiktoken encoding {encoding_name!r} failed the canary round-trip; see module docstring")
    return encoding


def spans_via_offsets(
    tokenizer: PreTrainedTokenizerBase, text: str, unk_policy: str = DEFAULT_UNK_POLICY, stats: UnkStats | None = None
) -> list[bytes]:
    """Splits text into byte spans using the tokenizer's offset mapping.

    Args:
        stats: optionally collects what the unknown token covered.
    """
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    raw = text.encode("utf-8")
    spans = []
    covered_until = 0
    for tid, tok, (_start, end) in zip(ids, tokens, enc["offset_mapping"]):
        m = BYTE_FALLBACK_RE.match(tok)
        if m:
            spans.append(bytes([int(m.group(1), 16)]))
            covered_until = max(covered_until, end)
            if stats is not None:
                stats.tokens += 1
                stats.bytes += 1
            continue
        span_end = max(end, covered_until)
        byte_start = len(text[:covered_until].encode("utf-8"))
        byte_end = len(text[:span_end].encode("utf-8"))
        is_unk = unk_id is not None and tid == unk_id
        if is_unk:
            # Only the unknown token's own bytes, without the preceding whitespace.
            own_start = len(text[: max(_start, covered_until)].encode("utf-8"))
            own = raw[own_start:byte_end]
            gap = raw[byte_start:own_start]
        else:
            own, gap = raw[byte_start:byte_end], b""
        if stats is not None:
            stats.tokens += 1
            stats.bytes += byte_end - byte_start
            if is_unk:
                stats.tokens_unk += 1
                stats.bytes_unk += len(own)
        if is_unk and unk_policy == "bytes":
            if gap:
                spans.append(gap)
            spans.extend(bytes([b]) for b in own)
        else:
            spans.append(gap + own)
        covered_until = span_end
    if spans and covered_until < len(text):
        # Attach a trailing gap to the last span so no bytes are lost.
        spans[-1] = spans[-1] + raw[len(text[:covered_until].encode("utf-8")) :]
    return spans


def spans_via_id_offset(tokenizer: PreTrainedTokenizerBase, text: str, offset: int) -> list[bytes]:
    """One byte per token with value id - offset; raises ValueError if out of range."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [bytes([i - offset]) for i in ids]


def spans_via_codepoint(tokenizer: PreTrainedTokenizerBase, text: str) -> list[bytes]:
    """One Unicode codepoint per token; raises for ids that cannot be encoded."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [chr(i).encode("utf-8") for i in ids]


def detect_span_method(tokenizer: PreTrainedTokenizerBase) -> str:
    """Returns the first span method that round-trips a check string, else raises ValueError."""
    try:
        spans = spans_via_byte_level(tokenizer, CANARY_TEXT)
        if b"".join(spans) == CANARY_TEXT.encode("utf-8"):
            return "byte_level"
    except KeyError:
        pass

    offset = getattr(tokenizer, "offset", None)
    if offset is not None:
        try:
            spans = spans_via_id_offset(tokenizer, CANARY_TEXT, offset)
            if b"".join(spans) == CANARY_TEXT.encode("utf-8"):
                return "id_offset"
        except (KeyError, ValueError):
            pass

    if getattr(tokenizer, "vocab_size", 0) >= 0x110000:
        try:
            spans = spans_via_codepoint(tokenizer, CANARY_TEXT)
            if b"".join(spans) == CANARY_TEXT.encode("utf-8"):
                return "codepoint"
        except (KeyError, ValueError, UnicodeEncodeError):
            pass

    if not tokenizer.is_fast:
        raise ValueError(
            f"{tokenizer.__class__.__name__} is not a 'fast' (Rust-backed) tokenizer, and none "
            "of byte-level-BPE, id-offset, or codepoint reconstruction round-tripped; the "
            "character-offset fallback needs offset_mapping, which only fast tokenizers "
            "provide (this repo likely has no tokenizer.json, and isn't byte-level-BPE, "
            "ByT5-style, or CANINE-style either)"
        )

    spans = spans_via_offsets(tokenizer, CANARY_TEXT)
    if b"".join(spans) != CANARY_TEXT.encode("utf-8"):
        raise ValueError(
            f"{tokenizer.__class__.__name__}: none of the span-reconstruction schemes in "
            "systems/hf_frontier/model.py round-trip the check string string exactly; this "
            "specific tokenizer's scheme isn't one of the ones handled here yet (see this "
            "module's own docstring); do not use its results without extending this module first"
        )
    return "offset_mapping"
