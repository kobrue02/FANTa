"""Compare how often the last word of a FLORES+ sentence is cut against all earlier words."""

import argparse
import bisect
import json
import os

from scripts.analysis import tokenization_examples as te
from scripts.analysis.whole_word_spans import words

DEFAULT_LANGS = ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn", "tur_Latn", "fin_Latn", "rus_Cyrl", "hin_Deva", "vie_Latn", "ind_Latn"]

SPLIT = "devtest"
OUT = "output/results/final_word_cuts.json"


def cut_flags(text: str, spans: list[bytes]) -> list[bool]:
    """One flag per word: is there a span boundary strictly inside it."""
    ends, pos = [], 0
    for sp in spans:
        pos += len(sp)
        ends.append(pos)
    char_byte, off = [], 0
    for ch in text:
        char_byte.append(off)
        off += len(ch.encode("utf-8"))
    char_byte.append(off)
    flags = []
    for a, b in words(text):
        i = bisect.bisect_right(ends, char_byte[a])
        flags.append(ends[i] < char_byte[b])
    return flags


def main() -> None:
    p = argparse.ArgumentParser(description="Compare how often the last word of a sentence is cut against the other words.")
    p.add_argument("--fanta-ckpt", required=True)
    p.add_argument("--fanta-vocab", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    args = p.parse_args()
    fanta, _, bpe = te.load_systems(args)
    groups = te.load_flores(SPLIT)
    result = {}
    for lang in args.langs:
        n = {k: [0, 0, 0, 0] for k in ("fanta", "bpe")}  # cut and total for the last word, then for the others
        for g in groups:
            text = g[lang]
            for key, spans in (("fanta", te.spans_fanta(fanta, text)), ("bpe", bpe.encode_spans(text))):
                flags = cut_flags(text, spans)
                if len(flags) < 2:
                    continue
                n[key][0] += flags[-1]
                n[key][1] += 1
                n[key][2] += sum(flags[:-1])
                n[key][3] += len(flags) - 1
        result[lang] = {k: {"last_word_cut": v[0] / max(v[1], 1), "other_words_cut": v[2] / max(v[3], 1), "sentences": v[1]} for k, v in n.items()}
        f, b = result[lang]["fanta"], result[lang]["bpe"]
        print(f"{lang:10s} FANTA last {f['last_word_cut']:.3f} others {f['other_words_cut']:.3f} | BPE last {b['last_word_cut']:.3f} others {b['other_words_cut']:.3f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
