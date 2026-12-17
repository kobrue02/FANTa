"""Held-out bits/byte and SIB-200 accuracy of mid-size FANTA vs BPE by Joshi resource level."""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from common.data.languages import lang2tax, lang_codes

ROOT = "output/results/exp/aligned_v3"
# mix codes that lang2tax only knows under another ISO-639-3 or macrolanguage name
JOSHI_ALIASES = {"bn": "ben_Beng", "ky": "kir_Cyrl", "no": "nob_Latn", "pa": "pan_Guru", "tl": "tgl_Latn", "zh": "cmn_Hans",
                 "zho_Hans": "cmn_Hans", "zho_Hant": "cmn_Hant"}
BPB_SOURCES = ("fineweb2", "wikipedia", "opus100")

DEFAULT_FANTA = "m5_a0.2.decoder"
DEFAULT_BPE = "bpe.decoder"
FANTA_ENC = "m5_a0.2.encoder"
BPE_ENC = "bpe.encoder"
SEEDS = ["s0", "s1"]


def load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def seed_mean(per_seed: list[dict[str, float]]) -> dict[str, float]:
    """Per-key mean over the seeds that have the key."""
    acc: dict[str, list[float]] = defaultdict(list)
    for d in per_seed:
        for k, v in d.items():
            acc[k].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def bpb_by_lang(model: str, source: str) -> dict[str, float] | None:
    d = load_json(f"{ROOT}/bpb/{model}_{source}.json")
    return None if d is None else {lang: v["bits_per_byte"] for lang, v in d["languages"].items()}


def sib_decoder(model: str, protocol: str) -> dict[str, float] | None:
    d = load_json(f"{ROOT}/lmeval/{model}_sib_{protocol}.json")
    return None if d is None else {k.removeprefix("sib200_"): v["acc,none"] for k, v in d["results"].items() if "acc,none" in v}


def sib_encoder(model: str, protocol: str) -> dict[str, float] | None:
    d = load_json(f"{ROOT}/sib_enc/{model}_{protocol}.json")
    return None if d is None else {k.removeprefix("sib200_"): v["acc,none"] for k, v in d["results"].items() if "acc,none" in v}


def level_of(key: str) -> int | None:
    """Joshi level of a mix code (`af`) or SIB-200 key (`ace_Arab`), or None if lang2tax has no entry."""
    if key in JOSHI_ALIASES:
        key = JOSHI_ALIASES[key]
    if "_" not in key:
        std, script = lang_codes._langcodes_forms(key)
        key = f"{std}_{script}" if script else std
    return lang2tax.resolve(key)


def by_level(fanta: dict[str, float], bpe: dict[str, float]) -> dict[int, dict[str, float]]:
    """Per level: language count, both means and mean paired difference (FANTA - BPE)."""
    langs = sorted(set(fanta) & set(bpe))
    groups: dict[int, list[str]] = defaultdict(list)
    for lang in langs:
        lvl = level_of(lang)
        if lvl is not None:
            groups[lvl].append(lang)
    return {lvl: {"n": len(ls), "fanta": float(np.mean([fanta[l] for l in ls])), "bpe": float(np.mean([bpe[l] for l in ls])),
                  "diff": float(np.mean([fanta[l] - bpe[l] for l in ls])),
                  "fanta_lower_share": float(np.mean([fanta[l] < bpe[l] for l in ls]))} for lvl, ls in sorted(groups.items())}


def show(title: str, rows: dict[int, dict[str, float]], higher_better: bool) -> None:
    print(f"\n== {title}")
    print("level   n   FANTA    BPE     diff   share of languages where FANTA is " + ("better" if higher_better else "better (lower)"))
    for lvl, r in rows.items():
        better = (1 - r["fanta_lower_share"]) if higher_better else r["fanta_lower_share"]
        print(f"  {lvl}  {r['n']:3d}  {r['fanta']:.3f}  {r['bpe']:.3f}  {r['diff']:+.3f}   {better:.0%}")


def main() -> None:
    p = argparse.ArgumentParser(description="Mid-size FANTA against BPE by resource level.")
    p.parse_args()

    def both(loader, fm: str, bm: str, *extra: str):  # type: ignore[no-untyped-def]
        f = seed_mean([d for s in SEEDS if (d := loader(f"{fm}.{s}", *extra)) is not None])
        b = seed_mean([d for s in SEEDS if (d := loader(f"{bm}.{s}", *extra)) is not None])
        return f, b

    for src in BPB_SOURCES:
        f, b = both(bpb_by_lang, DEFAULT_FANTA, DEFAULT_BPE, src)
        if f and b:
            show(f"held-out bits/byte, {src} (lower is better)", by_level(f, b), higher_better=False)
    for proto in ("zero_shot", "in_language"):
        f, b = both(sib_decoder, DEFAULT_FANTA, DEFAULT_BPE, proto)
        if f and b:
            show(f"SIB-200 decoder, {proto.replace('_', '-')} accuracy", by_level(f, b), higher_better=True)
    for proto in ("zero-shot", "in-language"):
        f, b = both(sib_encoder, FANTA_ENC, BPE_ENC, proto)
        if f and b:
            show(f"SIB-200 encoder, {proto} accuracy", by_level(f, b), higher_better=True)


if __name__ == "__main__":
    main()
