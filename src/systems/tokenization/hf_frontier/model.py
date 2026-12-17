"""Loads a HuggingFace tokenizer and reconstructs exact byte spans from it."""

import tiktoken
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from systems.tokenization.hf_frontier import helpers


class HFFrontierTokenizer:
    """HuggingFace tokenizer with induce_spans(raw); construct it with load()."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase | tiktoken.Encoding, span_method: str, unk_policy: str = helpers.DEFAULT_UNK_POLICY
    ) -> None:
        if unk_policy not in helpers.UNK_POLICIES:
            raise ValueError(f"unk_policy must be one of {helpers.UNK_POLICIES}, got {unk_policy!r}")
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.n_vocab if span_method == "tiktoken" else tokenizer.vocab_size
        self.span_method = span_method
        self.unk_policy = unk_policy
        self.unk_stats = helpers.UnkStats()  # only filled by the offset_mapping method

    @classmethod
    def load(
        cls, repo_id: str, trust_remote_code: bool = False, hf_token: str | None = None, unk_policy: str = helpers.DEFAULT_UNK_POLICY
    ) -> "HFFrontierTokenizer":
        """Loads only the tokenizer of repo_id; "tiktoken:{name}" loads a tiktoken encoding."""
        if repo_id.startswith(helpers.TIKTOKEN_PREFIX):
            encoding = helpers.load_tiktoken(repo_id[len(helpers.TIKTOKEN_PREFIX):])
            return cls(encoding, "tiktoken", unk_policy)
        tokenizer = AutoTokenizer.from_pretrained(
            repo_id, trust_remote_code=trust_remote_code, token=hf_token
        )
        span_method = helpers.detect_span_method(tokenizer)
        return cls(tokenizer, span_method, unk_policy)

    def induce_spans(self, raw: str | bytes | bytearray) -> list[bytes]:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        if self.span_method == "byte_level":
            return helpers.spans_via_byte_level(self.tokenizer, text)
        if self.span_method == "tiktoken":
            return helpers.spans_via_tiktoken(self.tokenizer, text)
        if self.span_method == "id_offset":
            return helpers.spans_via_id_offset(self.tokenizer, text, self.tokenizer.offset)
        if self.span_method == "codepoint":
            return helpers.spans_via_codepoint(self.tokenizer, text)
        return helpers.spans_via_offsets(self.tokenizer, text, self.unk_policy, self.unk_stats)
