"""Vocabulary-collapse and per-language fairness diagnostics shared by the tokenizers."""

from collections import Counter, defaultdict

TokenFreqByLang = dict[str, "Counter[bytes]"]


def avg_span_length(token_freq: TokenFreqByLang) -> float:
    total_spans = sum(sum(c.values()) for c in token_freq.values())
    total_len = sum(len(s) * n for c in token_freq.values() for s, n in c.items())
    return total_len / total_spans if total_spans else 0.0


def collapse_stats(token_freq: TokenFreqByLang, final_vocab: set[bytes]) -> tuple[float, int]:
    return avg_span_length(token_freq), len(final_vocab)


def report_collapse(token_freq: TokenFreqByLang, final_vocab: set[bytes]) -> None:
    avg_len, final_vocab_size = collapse_stats(token_freq, final_vocab)
    print(f"\nfinal vocab size={final_vocab_size}  avg span length={avg_len:.2f} bytes")
    if avg_len < 1.2:
        print("WARNING: near character-level collapse")
    elif avg_len > 40:
        print("WARNING: near full-sentence collapse")


def word_count(text: str | bytes) -> int:
    # Split bytes without decoding, since synthetic data is not valid UTF-8.
    if isinstance(text, str):
        return len(text.split())
    return len(bytes(text).split())


def fertility_by_lang(token_freq: TokenFreqByLang, train_groups: list[dict[str, str]]) -> dict[str, float]:
    """Return corpus-level tokens per word for each language."""
    from common.eval import metrics

    word_counts: dict[str, int] = defaultdict(int)
    for group in train_groups:
        for lang, text in group.items():
            word_counts[lang] += word_count(text)
    return {
        lang: metrics.fertility(sum(counter.values()), word_counts.get(lang, 0))
        for lang, counter in token_freq.items()
    }


def report_fertility(fertility_by_lang_dict: dict[str, float]) -> None:
    if not fertility_by_lang_dict:
        return
    print("\nfertility (tokens/word) by language:")
    for lang in sorted(fertility_by_lang_dict):
        print(f"  {lang}: {fertility_by_lang_dict[lang]:.2f}")


def report_stability(stability_by_lang_dict: dict[str, float]) -> None:
    if not stability_by_lang_dict:
        return
    print("\nboundary stability under 10% random byte deletion (1.0 = fully stable):")
    for lang in sorted(stability_by_lang_dict):
        score = stability_by_lang_dict[lang]
        flag = "  <-- WARNING: unstable" if score < 0.5 else ""
        print(f"  {lang}: {score:.3f}{flag}")
