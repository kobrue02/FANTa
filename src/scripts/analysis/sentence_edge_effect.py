"""How tokenizing one FLORES+ sentence at a time, instead of joined chunks, changes token counts."""

import argparse
import json
import os

from scripts.analysis import tokenization_examples as te
from scripts.analysis.final_word_cuts import DEFAULT_LANGS
from scripts.analysis.whole_word_spans import words

SPLIT = "devtest"
OUT = "output/results/sentence_edge_effect.json"


def last_word_cut_in_chunk(chunk: list[str], spans: list[bytes]) -> tuple[int, int]:
    """Return (cut, total) for the last word of every sentence in the chunk except the last one, which ends the text."""
    text = " ".join(chunk)
    ends, pos = [], 0
    for sp in spans:
        pos += len(sp)
        ends.append(pos)
    ends_set = set(ends)
    off, cut, total = 0, 0, 0
    for sent in chunk[:-1]:
        ws = words(sent)
        a, b = ws[-1]
        s, e = off + len(sent[:a].encode("utf-8")), off + len(sent[:b].encode("utf-8"))
        cut += any(s < c < e for c in ends_set)
        total += 1
        off += len(sent.encode("utf-8")) + 1
    return cut, total


def main() -> None:
    p = argparse.ArgumentParser(description="Measure how sentence-by-sentence tokenization changes token counts.")
    p.add_argument("--fanta-ckpt", required=True)
    p.add_argument("--fanta-vocab", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--chunk", type=int, default=5)
    args = p.parse_args()
    fanta, _, bpe = te.load_systems(args)
    groups = te.load_flores(SPLIT)
    result = {}
    for lang in args.langs:
        sents = [g[lang] for g in groups if g[lang].strip()]
        nbytes = sum(len(s.encode("utf-8")) for s in sents)
        row = {}
        for key, fn in (("fanta", lambda t: te.spans_fanta(fanta, t)), ("bpe", bpe.encode_spans)):
            alone = sum(len(fn(s)) for s in sents)
            chunked, cut, total = 0, 0, 0
            for i in range(0, len(sents) - args.chunk + 1, args.chunk):
                chunk = sents[i:i + args.chunk]
                spans = fn(" ".join(chunk))
                chunked += len(spans)
                c, t = last_word_cut_in_chunk(chunk, spans)
                cut, total = cut + c, total + t
            covered = sum(len(s.encode("utf-8")) for s in sents[: len(sents) - len(sents) % args.chunk])
            alone_cov = sum(len(fn(s)) for s in sents[: len(sents) - len(sents) % args.chunk])
            row[key] = {"bytes_per_token_alone": nbytes / alone, "bytes_per_token_chunked": covered / chunked,
                        "bytes_per_token_alone_same_sentences": covered / alone_cov, "mid_text_last_word_cut": cut / max(total, 1)}
        result[lang] = row
        f, b = row["fanta"], row["bpe"]
        print(f"{lang:9s} FANTA B/tok alone {f['bytes_per_token_alone_same_sentences']:.2f} chunked {f['bytes_per_token_chunked']:.2f} mid-text last-word cut {f['mid_text_last_word_cut']:.3f} | "
              f"BPE alone {b['bytes_per_token_alone_same_sentences']:.2f} chunked {b['bytes_per_token_chunked']:.2f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"chunk": args.chunk, "per_language": result}, f, indent=1)


if __name__ == "__main__":
    main()
