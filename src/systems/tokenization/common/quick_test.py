"""Console reports shared by the quick tests of the tokenizer trainers."""

from collections.abc import Sequence

from common.eval import metrics
from common.utils.vocab import TokenFreqByLang


def head_tail_mean(trace: Sequence[float], window: int = 5) -> tuple[float, float]:
    """Mean of the first and of the last `window` entries of a loss trace."""
    n = min(window, len(trace))
    return sum(trace[:n]) / n, sum(trace[-n:]) / n


def print_per_language_metrics(token_freq: TokenFreqByLang, header: str = "per-language metrics on the induced vocabulary") -> float:
    """Prints per-language compression and Renyi efficiency and returns the Gini coefficient of the efficiencies."""
    print(f"\n{header}:")
    renyi = {}
    for lang, counter in sorted(token_freq.items()):
        num_bytes = sum(len(span) * n for span, n in counter.items())
        num_tokens = sum(counter.values())
        rate = metrics.compression_rate(num_bytes, num_tokens)
        eff = metrics.renyi_efficiency(list(counter.values()))
        renyi[lang] = eff
        print(f"  {lang:16s} compression_rate={rate:6.3f}  renyi_efficiency={eff:.4f}")
    gini = metrics.gini_coefficient(list(renyi.values())) if renyi else 0.0
    print(f"\ngini coefficient across per-language renyi efficiency: {gini:.4f}")
    return gini


# Hand-written corpus, since the synthetic generator can produce invalid UTF-8.
QUICK_TEST_GROUPS = [
    {"eng": "The quick brown fox jumps over the lazy dog.", "deu": "Der schnelle braune Fuchs springt über den faulen Hund."},
    {"eng": "She sells seashells by the seashore.", "deu": "Sie verkauft Muscheln am Meeresufer."},
    {"eng": "A journey of a thousand miles begins with a single step.", "deu": "Eine Reise von tausend Meilen beginnt mit einem einzigen Schritt."},
    {"eng": "Knowledge is power, and power corrupts.", "deu": "Wissen ist Macht, und Macht korrumpiert."},
    {"eng": "The early bird catches the worm.", "deu": "Der frühe Vogel fängt den Wurm."},
] * 20
