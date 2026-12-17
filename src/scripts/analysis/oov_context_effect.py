"""Effect of tokenization context (single sentences vs joined chunks) on FANTA's out-of-vocabulary share."""

import argparse
import json
import os
import statistics

from scripts.analysis import tokenization_examples as te

SPLIT = "devtest"
OUT = "output/results/oov_context_effect.json"


def chunks(sents: list[str], limit: int) -> list[str]:
    """Join consecutive sentences into chunks of at most `limit` bytes; a longer sentence is its own chunk."""
    out, cur, size = [], [], 0
    for s in sents:
        n = len(s.encode("utf-8")) + 1
        if cur and size + n > limit:
            out.append(" ".join(cur))
            cur, size = [], 0
        cur.append(s)
        size += n
    if cur:
        out.append(" ".join(cur))
    return out


def measure(fanta, vocab: set[bytes], texts: list[str]) -> dict[str, float]:  # type: ignore[no-untyped-def]
    spans = oov = n_bytes = 0
    for t in texts:
        sp = te.spans_fanta(fanta, t)
        spans += len(sp)
        oov += sum(1 for s in sp if s not in vocab)
        n_bytes += len(t.encode("utf-8"))
    return {"spans": spans, "oov_share": oov / max(spans, 1), "bytes_per_span": n_bytes / max(spans, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description="Measure how tokenization context changes the OOV span share.")
    p.add_argument("--fanta-ckpt", required=True)
    p.add_argument("--fanta-vocab", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--langs", nargs="+", default=[], help="Default: every FLORES+ language except English.")
    p.add_argument("--chunk-bytes", type=int, default=4096)
    args = p.parse_args()
    fanta, vocab, _ = te.load_systems(args)
    groups = te.load_flores(SPLIT)
    langs = args.langs or sorted(k for k in groups[0] if k != te.EN)
    result = {}
    for lang in langs:
        if lang not in groups[0]:
            print(f"{lang}: not in {SPLIT}, skipped", flush=True)
            continue
        sents = [g[lang] for g in groups if g[lang].strip()]
        alone, chunked = measure(fanta, vocab, sents), measure(fanta, vocab, chunks(sents, args.chunk_bytes))
        result[lang] = {"alone": alone, "chunked": chunked}
        print(f"{lang:14s} OOV share alone {alone['oov_share']:.3f} chunked {chunked['oov_share']:.3f} | bytes/span alone {alone['bytes_per_span']:.2f} chunked {chunked['bytes_per_span']:.2f}", flush=True)
    macro = {key: {m: statistics.mean(r[key][m] for r in result.values()) for m in ("oov_share", "bytes_per_span")} for key in ("alone", "chunked")}
    print(f"\nmacro over {len(result)} languages: {macro}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"chunk_bytes": args.chunk_bytes, "macro": macro, "per_language": result}, f, indent=1)


if __name__ == "__main__":
    main()
