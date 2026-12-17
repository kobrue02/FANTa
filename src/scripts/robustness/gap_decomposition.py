"""Split the per-language bits-per-byte gap between FANTA and BPE into OOV and in-vocabulary parts."""

import argparse
import json
import math
import os

import numpy as np

from scripts.robustness import gap_levels

LN2 = math.log(2)

GAP_JSON = "output/results/gap_by_language.json"
TOP = 12


def decompose(fanta: dict[str, dict], bpe: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Per language: both bits per byte, the FANTA parts, the OOV byte share s and the gap split, assuming BPE pays the same per byte on spelled spans."""
    out = {}
    for lang in sorted(set(fanta) & set(bpe)):
        f, b = fanta[lang], bpe[lang]
        if "oov_byte_nats" not in f:
            continue
        nb = f["bytes"]
        parts = {k: f[k] / LN2 / nb for k in ("in_vocab_nats", "oov_decision_nats", "oov_byte_nats")}
        s = f["oov_span_bytes"] / nb
        bb = b["bits_per_byte"]
        excess_oov = parts["oov_decision_nats"] + parts["oov_byte_nats"] - bb * s
        excess_in = parts["in_vocab_nats"] - bb * (1 - s)
        gap = f["bits_per_byte"] - bb
        out[lang] = {"fanta_bpb": f["bits_per_byte"], "bpe_bpb": bb, "ratio": f["bits_per_byte"] / bb, "oov_byte_share": s, **parts,
                     "excess_oov": excess_oov, "excess_in_vocab": excess_in, "gap": gap, "share_of_gap_from_oov": excess_oov / gap if gap else float("nan"),
                     "bits_per_oov_byte": (parts["oov_decision_nats"] + parts["oov_byte_nats"]) / s if s else float("nan")}
    return out


def pooled(rows: dict[str, dict[str, float]], fanta: dict[str, dict], langs: list[str] | None = None) -> dict[str, float]:
    """Byte-weighted split of the pooled gap over `langs` (default all)."""
    langs = langs or list(rows)
    w = np.array([fanta[l]["bytes"] for l in langs], dtype=float)
    ex_oov = float(np.average([rows[l]["excess_oov"] for l in langs], weights=w))
    ex_in = float(np.average([rows[l]["excess_in_vocab"] for l in langs], weights=w))
    gap = ex_oov + ex_in
    return {"n": len(langs), "pooled_gap_bits_per_byte": gap, "excess_oov": ex_oov, "excess_in_vocab": ex_in, "share_from_oov": ex_oov / gap if gap else float("nan"),
            "oov_byte_share": float(np.average([rows[l]["oov_byte_share"] for l in langs], weights=w))}


def summary(rows: dict, fanta: dict, levels: dict[str, int] | None) -> dict:
    from scipy.stats import spearmanr

    langs = list(rows)
    res = {"all": pooled(rows, fanta),
           "rho_gap_vs_oov_byte_share": float(spearmanr([rows[l]["gap"] for l in langs], [rows[l]["oov_byte_share"] for l in langs]).statistic),
           "rho_gap_vs_excess_oov": float(spearmanr([rows[l]["gap"] for l in langs], [rows[l]["excess_oov"] for l in langs]).statistic),
           "share_languages_in_vocab_cheaper_than_bpe": float(np.mean([rows[l]["excess_in_vocab"] < 0 for l in langs]))}
    if levels:
        res["by_level"] = {str(lvl): pooled(rows, fanta, [l for l in langs if levels.get(l) == lvl]) for lvl in sorted({levels[l] for l in langs if l in levels})}
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Decompose the FANTA/BPE bits-per-byte gap per language.")
    p.add_argument("--fanta", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    fanta = json.load(open(args.fanta, encoding="utf-8"))["languages"]
    bpe = json.load(open(args.bpe, encoding="utf-8"))["languages"]
    levels = None
    if GAP_JSON and os.path.exists(GAP_JSON):
        levels = gap_levels.load_levels(GAP_JSON)
    rows = decompose(fanta, bpe)
    res = summary(rows, fanta, levels)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": res, "languages": rows}, f, indent=1)
    a = res["all"]
    print(f"{a['n']} languages | pooled gap {a['pooled_gap_bits_per_byte']:+.3f} bits/byte = OOV text {a['excess_oov']:+.3f} ({a['share_from_oov']:.0%}) + in-vocabulary text "
          f"{a['excess_in_vocab']:+.3f} | OOV bytes {a['oov_byte_share']:.0%} | in-vocabulary text cheaper than BPE's average in "
          f"{res['share_languages_in_vocab_cheaper_than_bpe']:.0%} of the languages | rho(gap, OOV byte share) {res['rho_gap_vs_oov_byte_share']:+.2f}")
    for lvl, v in res.get("by_level", {}).items():
        print(f"level {lvl} (n={v['n']}): gap {v['pooled_gap_bits_per_byte']:+.3f} = OOV {v['excess_oov']:+.3f} + in-vocab {v['excess_in_vocab']:+.3f} ({v['share_from_oov']:.0%} from OOV)")
    print(f"{'language':10s}{'ratio':>7s}{'OOV B%':>8s}{'excess OOV':>12s}{'excess in':>11s}{'bits/OOV B':>12s}")
    for l in sorted(rows, key=lambda x: -rows[x]["ratio"])[: TOP]:
        r = rows[l]
        print(f"{l:10s}{r['ratio']:7.3f}{r['oov_byte_share']:8.1%}{r['excess_oov']:12.3f}{r['excess_in_vocab']:11.3f}{r['bits_per_oov_byte']:12.3f}")


if __name__ == "__main__":
    main()
