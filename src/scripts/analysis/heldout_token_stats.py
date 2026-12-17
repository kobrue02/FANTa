"""Per-language OOV share and cross-language token sharing of FANTA and BPE on the held-out documents."""

import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict

from common.data.spec import loader
from common.data.spec.schema import load_spec
from scripts.analysis import tokenization_examples as te
from scripts.analysis.resource_level_downstream import level_of

SPEC = "configs/data/mix_mid.yml"
OUT = "output/results/heldout_token_stats.json"


def sharing(counts: dict[str, Counter], min_bytes: int) -> dict[str, dict[str, float]]:
    """Per language: occurrence and type share of tokens (at least `min_bytes` long) that occur in another language."""
    langs_of: dict[bytes, int] = defaultdict(int)
    for c in counts.values():
        for tok in c:
            if len(tok) >= min_bytes:
                langs_of[tok] += 1
    out = {}
    for lang, c in counts.items():
        toks = {t: n for t, n in c.items() if len(t) >= min_bytes}
        occ, types = sum(toks.values()), len(toks)
        out[lang] = {"occurrence_share": sum(n for t, n in toks.items() if langs_of[t] > 1) / max(occ, 1),
                     "type_share": sum(1 for t in toks if langs_of[t] > 1) / max(types, 1)}
    return out


def macro(per_language: dict[str, dict[str, float]], key: str) -> float:
    return statistics.mean(v[key] for v in per_language.values())


def main() -> None:
    p = argparse.ArgumentParser(description="Per-language OOV share and shared vocabulary on the held-out documents.")
    p.add_argument("--fanta-ckpt", required=True)
    p.add_argument("--fanta-vocab", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    fanta, vocab, bpe = te.load_systems(args)
    spec = load_spec(SPEC)
    stats: dict[str, dict[str, float]] = defaultdict(lambda: Counter())  # type: ignore[arg-type]
    fanta_used: dict[str, Counter] = defaultdict(Counter)
    bpe_used: dict[str, Counter] = defaultdict(Counter)
    docs: Counter = Counter()
    t0, last = time.time(), None
    for item in loader.iter_role(spec, "heldout", order="by_language"):
        lang = item.lang
        if lang is None:
            continue
        docs[lang] += 1
        if lang != last:
            print(f"{time.time() - t0:7.0f}s {lang} ({len(docs)} languages)", flush=True)
            last = lang
        text = item.group[lang]
        spans = te.spans_fanta(fanta, text)
        s = stats[lang]
        s["bytes"] += len(text.encode("utf-8"))
        s["spans"] += len(spans)
        for sp in spans:
            if sp in vocab:
                fanta_used[lang][sp] += 1
            else:
                s["oov_spans"] += 1
                s["oov_bytes"] += len(sp)
        bpe_used[lang].update(bpe.encode_spans(text))
    per_language = {lang: {"spans": int(s["spans"]), "bytes": int(s["bytes"]),
                           "oov_span_share": s["oov_spans"] / max(s["spans"], 1), "oov_byte_share": s["oov_bytes"] / max(s["bytes"], 1),
                           "level": level_of(lang)} for lang, s in sorted(stats.items())}
    oov = {"macro_oov_span_share": macro(per_language, "oov_span_share"), "macro_oov_byte_share": macro(per_language, "oov_byte_share"),
           "min_oov_byte_share": min((v["oov_byte_share"], k) for k, v in per_language.items()),
           "max_oov_byte_share": max((v["oov_byte_share"], k) for k, v in per_language.items())}
    result = {"spec": SPEC, "languages": len(per_language), "oov": oov, "per_language_oov": per_language, "sharing": {}}
    for min_bytes in (1, 2):
        for name, used in (("fanta", fanta_used), ("bpe", bpe_used)):
            per = sharing(used, min_bytes)
            result["sharing"][f"{name}_min{min_bytes}"] = {"occurrence_share": macro(per, "occurrence_share"),
                                                           "type_share": macro(per, "type_share"), "per_language": per}
    for k, v in oov.items():
        print(f"{k}: {v}")
    for k, v in result["sharing"].items():
        print(f"sharing {k}: occurrences {v['occurrence_share']:.3f}, types {v['type_share']:.3f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
