"""Share of FLORES+ devtest words that a tokenizer keeps in one piece."""

import argparse
import bisect
import json
import os
import re
import unicodedata

from scripts.analysis import tokenization_examples as te

WORD = re.compile(r"\S+")

SPLIT = "devtest"
OUT = "output/results/whole_word_spans.json"


def lexical(ch: str) -> bool:
    return unicodedata.category(ch)[0] not in "PSZC"


def words(text: str) -> list[tuple[int, int]]:
    """(start, end) character offsets of each word, edge punctuation stripped."""
    out = []
    for m in WORD.finditer(text):
        a, b = m.start(), m.end()
        while a < b and not lexical(text[a]):
            a += 1
        while b > a and not lexical(text[b - 1]):
            b -= 1
        if b > a:
            out.append((a, b))
    return out


def word_stats(text: str, spans: list[bytes], vocab: set[bytes] | None) -> dict[str, int] | None:
    data = text.encode("utf-8")
    if b"".join(spans) != data:
        return None
    ends, pos = [], 0
    for sp in spans:
        pos += len(sp)
        ends.append(pos)
    char_byte, off = [], 0
    for ch in text:
        char_byte.append(off)
        off += len(ch.encode("utf-8"))
    char_byte.append(off)
    n = {"words": 0, "uncut": 0, "exact": 0, "exact_in_vocab": 0, "chars": 0}
    for a, b in words(text):
        s, e = char_byte[a], char_byte[b]
        i = bisect.bisect_right(ends, s)
        n["words"] += 1
        n["chars"] += b - a
        if ends[i] >= e:
            n["uncut"] += 1
            lo = ends[i] - len(spans[i])
            around = data[lo:s] + data[e:ends[i]]
            if not any(lexical(c) for c in around.decode("utf-8", errors="ignore")):
                n["exact"] += 1
                if vocab is not None and spans[i] in vocab:
                    n["exact_in_vocab"] += 1
    return n


def add(total: dict[str, int], n: dict[str, int]) -> None:
    for k, v in n.items():
        total[k] = total.get(k, 0) + v


def shares(n: dict[str, int]) -> dict[str, float]:
    w = max(n["words"], 1)
    return {"words": n["words"], "mean_chars": n["chars"] / w, "uncut": n["uncut"] / w, "exact": n["exact"] / w, "exact_in_vocab": n["exact_in_vocab"] / w}


def main() -> None:
    p = argparse.ArgumentParser(description="Share of words a tokenizer keeps in one piece on FLORES+ devtest.")
    p.add_argument("--fanta-ckpt", required=True)
    p.add_argument("--fanta-vocab", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-mean-word-chars", type=float, default=12.0)
    args = p.parse_args()
    fanta, vocab, bpe = te.load_systems(args)
    groups = te.load_flores(SPLIT)
    langs = sorted(groups[0])
    per_lang: dict[str, dict] = {}
    bad = 0
    for lang in langs:
        tot = {"fanta": {}, "bpe": {}}
        for g in groups:
            text = g[lang]
            for key, spans, v in (("fanta", te.spans_fanta(fanta, text), vocab), ("bpe", bpe.encode_spans(text), None)):
                n = word_stats(text, spans, v)
                if n is None:
                    bad += 1
                    continue
                add(tot[key], n)
        per_lang[lang] = {k: shares(v) for k, v in tot.items() if v}
        f = per_lang[lang]["fanta"]
        print(f"{lang:12s} words {f['words']:6d} len {f['mean_chars']:5.1f}  FANTA uncut {f['uncut']:.3f} exact {f['exact']:.3f} in-vocab {f['exact_in_vocab']:.3f}  BPE exact {per_lang[lang]['bpe']['exact']:.3f}", flush=True)
    kept = [l for l in langs if per_lang[l]["fanta"]["mean_chars"] <= args.max_mean_word_chars]
    skipped = [l for l in langs if l not in kept]
    agg = {}
    for key in ("fanta", "bpe"):
        macro = {m: sum(per_lang[l][key][m] for l in kept) / len(kept) for m in ("uncut", "exact", "exact_in_vocab")}
        pooled_words = sum(per_lang[l][key]["words"] for l in kept)
        pooled = {m: sum(per_lang[l][key][m] * per_lang[l][key]["words"] for l in kept) / pooled_words for m in ("uncut", "exact", "exact_in_vocab")}
        agg[key] = {"macro": macro, "pooled": pooled, "words": pooled_words}
    print(f"\n{len(kept)} languages with word delimiters, {len(skipped)} left out: {' '.join(skipped)}; {bad} sentences skipped (spans do not rebuild the text)")
    for key in ("fanta", "bpe"):
        print(key, "macro", {k: round(v, 3) for k, v in agg[key]["macro"].items()}, "pooled", {k: round(v, 3) for k, v in agg[key]["pooled"].items()})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"per_language": per_lang, "aggregate": agg, "kept": kept, "skipped_no_word_delimiters": skipped}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
