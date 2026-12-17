"""Tokenizer metrics of FANTA and a rule-based word segmenter, charging OOV spans as one token or one per byte."""

import argparse
import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
import regex

from common.utils import vocab as vocab_lib
from common.eval import metrics

NO_SPACE_SCRIPTS = r"\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}\p{Tibetan}"
WORD_RX = regex.compile(rf"[{NO_SPACE_SCRIPTS}]\p{{M}}*| ?(?:(?![{NO_SPACE_SCRIPTS}])[\p{{L}}\p{{M}}\p{{N}}])+| ?[^\s\p{{L}}\p{{M}}\p{{N}}]+|\s+")

SPEC = "configs/data/mix_mid.yml"
VOCAB_SIZE = 128000


def word_spans(raw: bytes) -> list[bytes]:
    """Rule-based word segmentation of UTF-8 bytes, partitioning the input."""
    text = raw.decode("utf-8", errors="replace")
    return [m.encode("utf-8") for m in WORD_RX.findall(text)]


def in_vocab(span: bytes, vocab: set[bytes]) -> bool:
    """Single bytes are always in vocabulary; longer spans only if the lookup vocabulary holds them."""
    return len(span) == 1 or span in vocab


def count_text(induce: Callable[[bytes], list[bytes]], vocab: set[bytes], raw: bytes) -> dict[str, int]:
    spans = induce(raw)
    oov = [s for s in spans if not in_vocab(s, vocab)]
    return {"bytes": len(raw), "headline": len(spans), "charged": len(spans) - len(oov) + sum(len(s) for s in oov),
            "oov_spans": len(oov), "oov_bytes": sum(len(s) for s in oov)}


def parity_stats(parity: dict[str, float]) -> dict[str, float]:
    v = np.array(sorted(parity.values()), dtype=float)
    return {"gini": metrics.gini_coefficient(v), "spread": float(v[-1] / v[0]), "p95_p5": float(np.percentile(v, 95) / np.percentile(v, 5))}


def score_groups(counts: list[dict[str, dict[str, int]]], anchor: str = "en") -> dict[str, dict[str, float]]:
    """Return {accounting: metrics} from per-group counts, using the formulas of cross_tokenizer.evaluate_on_groups."""
    out = {}
    for acc in ("headline", "charged"):
        comp: dict[str, list[float]] = defaultdict(list)
        tok_l: dict[str, int] = defaultdict(int)
        tok_a: dict[str, int] = defaultdict(int)
        for group in counts:
            for lang, c in group.items():
                comp[lang].append(c["bytes"] / max(c[acc], 1))
            if anchor in group:
                for lang, c in group.items():
                    tok_l[lang] += c[acc]
                    tok_a[lang] += group[anchor][acc]
        parity = {lang: tok_l[lang] / tok_a[lang] for lang in comp if tok_a.get(lang)}
        out[acc] = {"compression": float(np.mean([np.mean(v) for v in comp.values()])), **parity_stats(parity), "n_languages": len(parity),
                    "median_parity": float(np.median(list(parity.values())))}
        out[acc]["parity"] = parity  # type: ignore[assignment]
    return out


def score_docs(counts_by_lang: dict[str, dict[str, int]]) -> dict[str, float]:
    """Macro compression and OOV shares of held-out documents, headline and charged."""
    rows = {}
    for lang, c in counts_by_lang.items():
        rows[lang] = {"headline_compression": c["bytes"] / max(c["headline"], 1), "charged_compression": c["bytes"] / max(c["charged"], 1),
                      "oov_span_share": c["oov_spans"] / max(c["headline"], 1), "oov_byte_share": c["oov_bytes"] / max(c["bytes"], 1)}
    return {k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))} if rows else {}


def word_token_freq(spec, role: str, cache_dir: str, langs: list[str] | None = None) -> vocab_lib.TokenFreqByLang:
    """Return {lang: Counter[word spans]} over the role's cached extraction documents."""
    from scripts.data_prep import extract_fanta_vocab as hv

    freq: vocab_lib.TokenFreqByLang = {}
    for i, lang in enumerate(langs or hv.role_languages(spec, role)):
        docs = hv.language_sample(spec, role, lang, cache_dir=cache_dir, require_cache=True)["docs"]
        c: Counter[bytes] = Counter()
        for d in docs:
            c.update(word_spans(d.encode("utf-8")))
        freq[lang] = c
        print(f"[{i + 1}] {lang}: {len(docs):,} docs, {len(c):,} distinct words", flush=True)
    return freq


def vocab_set(token_freq: vocab_lib.TokenFreqByLang, size: int) -> set[bytes]:
    """Apply FANTA's balanced vocabulary rule to any span frequencies."""
    return {span for span, _, _ in vocab_lib.vocab_with_stats_balanced(token_freq, size)}


def evaluate(induce: Callable[[bytes], list[bytes]], vocab: set[bytes], corpora, anchor: str = "en") -> dict:
    groups = corpora.parallel.get("bouquet_test", [])
    counts = []
    for g in groups:
        counts.append({lang: count_text(induce, vocab, t.encode("utf-8") if isinstance(t, str) else bytes(t)) for lang, t in g.items()})
    docs: dict[str, dict[str, int]] = {}
    for lang, texts in corpora.docs.items():
        tot: dict[str, int] = defaultdict(int)
        for t in texts:
            for k, v in count_text(induce, vocab, t.encode("utf-8")).items():
                tot[k] += v
        docs[lang] = dict(tot)
    return {"bouquet_test": score_groups(counts, anchor), "mix_heldout_macro": score_docs(docs), "vocabulary_entries": len(vocab)}


def main() -> None:
    p = argparse.ArgumentParser(description="FANTA tokenizer metrics with OOV spans counted as one token or per byte.")
    p.add_argument("--system", choices=["word", "fanta"], required=True)
    p.add_argument("--cache-dir", default=os.path.expandvars("$B/harvest_cache"), help="Harvest sample cache (system word).")
    p.add_argument("--checkpoint", help="FANTA checkpoint (system fanta).")
    p.add_argument("--vocab-json", help="FANTA vocabulary (system fanta).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from common.data.spec import load_spec
    from common.eval import spec_eval

    spec = load_spec(SPEC)
    if args.system == "word":
        induce = word_spans
        vocab = vocab_set(word_token_freq(spec, "vocab_harvest", args.cache_dir), VOCAB_SIZE)
    else:
        from systems.pretraining import tokenizer_adapter
        from systems.tokenization.fanta import induction, inference

        model = inference.load_checkpoint(args.checkpoint, device=args.device)
        induce = lambda raw: induction.induce_spans(model, raw, args.device)  # noqa: E731
        _, span_to_id = tokenizer_adapter.TokenizerAdapter._span_id_space(args.vocab_json)
        vocab = set(span_to_id)
    corpora = spec_eval.load_eval_corpora(spec, ["bouquet_test", "mix_heldout"])
    result = evaluate(induce, vocab, corpora)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({args.system: result}, f, indent=1)
    for acc in ("headline", "charged"):
        r = result["bouquet_test"][acc]
        print(f"{args.system:6s} {acc:9s} compression {r['compression']:.3f} gini {r['gini']:.4f} spread {r['spread']:.2f} P95/P5 {r['p95_p5']:.2f} "
              f"({r['n_languages']} languages)")
    print("held-out documents (macro):", {k: round(v, 3) for k, v in result["mix_heldout_macro"].items()})


if __name__ == "__main__":
    main()
