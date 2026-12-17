"""Fixed-vocabulary extraction that applies one budget after training over all languages' byte spans."""

import json
from collections import Counter

TokenFreqByLang = dict[str, "Counter[bytes]"]
VocabEntries = list[tuple[bytes, int, dict[str, int]]]


def _bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 byte-to-unicode map, which keeps any byte string JSON-safe and reversible."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = _bytes_to_unicode()
UNICODE_TO_BYTE = {ch: b for b, ch in BYTE_TO_UNICODE.items()}


def token_to_bytes(token_str: str) -> bytes:
    """Return the raw bytes of a byte-level token string (inverse of `span_to_token_string`)."""
    return bytes(UNICODE_TO_BYTE[ch] for ch in token_str)


def span_to_token_string(span: bytes) -> str:
    return "".join(BYTE_TO_UNICODE[b] for b in span)


def vocab_with_stats(token_freq_by_lang: TokenFreqByLang, k: int) -> VocabEntries:
    """Return the top-k (span, total_count, per_lang) entries by total frequency."""
    merged: Counter[bytes] = Counter()
    for counter in token_freq_by_lang.values():
        merged.update(counter)
    top = merged.most_common(k)
    return [
        (
            span,
            total,
            {lang: c[span] for lang, c in token_freq_by_lang.items() if c[span] > 0},
        )
        for span, total in top
    ]


def top_k_by_frequency(token_freq_by_lang: TokenFreqByLang, k: int) -> set[bytes]:
    merged: Counter[bytes] = Counter()
    for counter in token_freq_by_lang.values():
        merged.update(counter)
    return {span for span, _ in merged.most_common(k)}


def vocab_with_stats_balanced(
    token_freq_by_lang: TokenFreqByLang, k: int, min_per_lang: int | None = None
) -> VocabEntries:
    """Like `vocab_with_stats`, but keep at least `min_per_lang` (default k // n_langs) top spans of every language."""
    langs = list(token_freq_by_lang)
    if min_per_lang is None:
        min_per_lang = k // len(langs) if langs else 0

    reserved: set[bytes] = set()
    for lang in langs:
        reserved.update(span for span, _ in token_freq_by_lang[lang].most_common(min_per_lang))

    merged: Counter[bytes] = Counter()
    for counter in token_freq_by_lang.values():
        merged.update(counter)

    remaining_k = max(0, k - len(reserved))
    # Over-fetch so that enough remain after filtering out `reserved`.
    remainder = [
        span for span, _ in merged.most_common(k + len(reserved)) if span not in reserved
    ][:remaining_k]

    selected = reserved | set(remainder)
    ranked = sorted(selected, key=lambda span: -merged[span])
    return [
        (
            span,
            merged[span],
            {lang: c[span] for lang, c in token_freq_by_lang.items() if c[span] > 0},
        )
        for span in ranked
    ]


def save_vocab_json(entries: VocabEntries, path: str) -> None:
    """Write vocab.json as {token_string: id} with ids in entry order."""
    vocab = {span_to_token_string(span): i for i, (span, _, _) in enumerate(entries)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def save_vocab_stats(entries: VocabEntries, path: str) -> None:
    """Write per-entry total and per-language frequencies next to the vocabulary."""
    records = [
        {
            "token": span_to_token_string(span),
            "total_count": total,
            "per_lang": per_lang,
        }
        for span, total, per_lang in entries
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def report_and_save_vocab(
    token_freq: TokenFreqByLang,
    vocab_size: int,
    vocab_out: str,
    vocab_stats_out: str,
    vocab_preview: int,
    min_per_lang: int | None = None,
) -> VocabEntries:
    """Preview and save the final vocabulary after training and return its entries.

    Args:
        min_per_lang: None keeps the global top-k, a value uses `vocab_with_stats_balanced`.
        vocab_out: an empty path skips the file, as for `vocab_stats_out`.
    """
    entries = (
        vocab_with_stats_balanced(token_freq, vocab_size, min_per_lang)
        if min_per_lang is not None
        else vocab_with_stats(token_freq, vocab_size)
    )
    if vocab_preview:
        print(f"\ntop {min(vocab_preview, len(entries))} vocab entries by frequency:")
        for span, total, per_lang in entries[:vocab_preview]:
            langs = ", ".join(
                f"{lang}:{c}" for lang, c in sorted(per_lang.items(), key=lambda kv: -kv[1])
            )
            print(f"  {total:6d}  {span!r:20s} [{langs}]")
    if vocab_out:
        save_vocab_json(entries, vocab_out)
        print(f"\nsaved vocab ({len(entries)} entries) to {vocab_out}")
    if vocab_stats_out:
        save_vocab_stats(entries, vocab_stats_out)
        print(f"saved per-entry frequency/language stats to {vocab_stats_out}")
    return entries
