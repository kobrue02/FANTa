"""Per-language FANTA/BPE bits-per-byte ratio and its association with OOV share and cuts inside characters."""

import argparse
import json
import os
import statistics

import numpy as np

from common.data.languages import lang_codes
from common.data.mix import fineweb2
from common.eval import metrics
from scripts.analysis.resource_level_downstream import level_of

SPOTLIGHT = ("zh", "ja", "my", "kn", "bo", "th", "km", "wuu", "vi", "en", "de")

OOV_JSON = "output/results/heldout_token_stats.json"
CUTS = "output/results/char_boundary_cuts.json"
MIN_BYTES = "min2"
OUT = "output/results/gap_by_language.json"


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def script_of(code: str) -> str:
    return "Latn" if code == "en" else fineweb2.CODE_TO_CONFIG[code].split("_")[1]


def cuts_by_mix_code(path: str) -> dict[str, float]:
    norm = lang_codes.Normalizer(None)
    out: dict[str, float] = {}
    for key, share in load(path)["share_cuts_inside_character"].items():
        code = norm.key(key)
        if code is not None:
            out.setdefault(code, share)
    return out


def summarize(values: list[float]) -> dict[str, float]:
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def adj_r2(r2: float, n: int, p: int) -> float:
    return 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)


def design(langs: list[str], table: dict[str, dict[str, float]], names: list[str], scripts: dict[str, str] | None) -> np.ndarray:
    cols = [np.ones(len(langs))] + [metrics.ranks(np.asarray([table[l][k] for l in langs])) for k in names]
    if scripts is not None:  # script dummies; scripts with fewer than 3 languages are pooled into 'other'
        count: dict[str, int] = {}
        for sc in scripts.values():
            count[sc] = count.get(sc, 0) + 1
        group = [scripts[l] if count[scripts[l]] >= 3 else "other" for l in langs]
        levels = sorted(set(group))[1:]  # one level is the reference
        cols += [np.asarray([1.0 if g == lv else 0.0 for g in group]) for lv in levels]
    return np.column_stack(cols)


def fit(langs: list[str], table: dict[str, dict[str, float]], names: list[str], scripts: dict[str, str] | None = None) -> tuple[float, int, np.ndarray]:
    """Return (R2, number of predictors, residuals) of the rank-transformed gap on the ranks of `names` plus script dummies."""
    y = metrics.ranks(np.asarray([table[l]["gap"] for l in langs]))
    X = design(langs, table, names, scripts)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(1 - resid.var() / y.var()), X.shape[1] - 1, resid


PREDICTORS = ("oov_byte_share", "oov_span_share", "cuts", "spelled_span_bytes", "fanta_compression", "bpe_compression", "compression_advantage",
              "bpe_bpb", "fanta_sharing", "bpe_sharing", "sharing_deficit", "level", "train_bytes")
# nested sets in the order they are added
SETS = (("oov", ["oov_byte_share"]), ("cuts", ["cuts"]), ("oov+cuts", ["oov_byte_share", "cuts"]),
        ("oov+cuts+spelled length", ["oov_byte_share", "cuts", "spelled_span_bytes"]),
        ("oov+cuts+compression advantage", ["oov_byte_share", "cuts", "compression_advantage"]),
        ("oov+cuts+BPE difficulty", ["oov_byte_share", "cuts", "bpe_bpb"]),
        ("oov+cuts+sharing deficit", ["oov_byte_share", "cuts", "sharing_deficit"]),
        ("oov+cuts+level", ["oov_byte_share", "cuts", "level"]),
        ("oov+cuts+train bytes", ["oov_byte_share", "cuts", "train_bytes"]))


def main() -> None:
    p = argparse.ArgumentParser(description="Relate the per-language FANTA/BPE bits-per-byte gap to OOV share and cuts inside characters.")
    p.add_argument("--fanta", required=True)
    p.add_argument("--bpe", required=True)
    args = p.parse_args()
    f, b = load(args.fanta), load(args.bpe)
    langs = sorted(set(f["languages"]) & set(b["languages"]))
    fb = {l: f["languages"][l]["bits_per_byte"] for l in langs}
    bb = {l: b["languages"][l]["bits_per_byte"] for l in langs}
    ratio = {l: fb[l] / bb[l] for l in langs}
    stats = load(OOV_JSON)
    oov = stats["per_language_oov"]
    share_f = stats["sharing"][f"fanta_{MIN_BYTES}"]["per_language"]
    share_b = stats["sharing"][f"bpe_{MIN_BYTES}"]["per_language"]
    cuts = cuts_by_mix_code(CUTS)
    level = {l: level_of(l) for l in langs}
    script = {l: script_of(l) for l in langs}

    table: dict[str, dict[str, float]] = {}
    for l in langs:
        row = {"gap": ratio[l], "bpe_bpb": bb[l],
               "fanta_compression": f["languages"][l]["bytes"] / f["languages"][l]["targets"],
               "bpe_compression": b["languages"][l]["bytes"] / b["languages"][l]["targets"]}
        row["compression_advantage"] = row["fanta_compression"] / row["bpe_compression"]
        if level[l] is not None:
            row["level"] = level[l]
        if l in oov:
            o = oov[l]
            row["oov_byte_share"], row["oov_span_share"] = o["oov_byte_share"], o["oov_span_share"]
            if o["oov_span_share"] > 0:
                row["spelled_span_bytes"] = (o["oov_byte_share"] * o["bytes"]) / (o["oov_span_share"] * o["spans"])
        if l in cuts:
            row["cuts"] = cuts[l]
        if l in share_f and l in share_b:
            row["fanta_sharing"], row["bpe_sharing"] = share_f[l]["occurrence_share"], share_b[l]["occurrence_share"]
            row["sharing_deficit"] = row["bpe_sharing"] - row["fanta_sharing"]
        table[l] = row

    overall = {"languages": len(langs), "pooled_fanta": f["pooled_bits_per_byte"], "pooled_bpe": b["pooled_bits_per_byte"],
               "pooled_ratio": f["pooled_bits_per_byte"] / b["pooled_bits_per_byte"], "mean_fanta": f["mean_bits_per_byte"],
               "mean_bpe": b["mean_bits_per_byte"], "gini_fanta": metrics.gini_coefficient(list(fb.values())),
               "gini_bpe": metrics.gini_coefficient(list(bb.values())), "ratio": summarize(list(ratio.values())),
               "languages_where_fanta_better": [l for l in langs if ratio[l] < 1]}
    by_level = {}
    for lvl in sorted({v for v in level.values() if v is not None}):
        ls = [l for l in langs if level[l] == lvl]
        by_level[lvl] = {"languages": len(ls), "fanta": statistics.mean(fb[l] for l in ls), "bpe": statistics.mean(bb[l] for l in ls),
                         "ratio": summarize([ratio[l] for l in ls]), "difference": statistics.mean(fb[l] - bb[l] for l in ls)}
    by_script = {}
    for sc in sorted(set(script.values())):
        ls = [l for l in langs if script[l] == sc]
        if len(ls) >= 3:
            by_script[sc] = {"languages": len(ls), "ratio": summarize([ratio[l] for l in ls])}
    ordered = sorted(langs, key=lambda l: ratio[l])

    corr = {}
    for k in PREDICTORS:
        have = [l for l in langs if k in table[l]]
        if len(have) >= 10:
            corr[k] = {"n": len(have), "spearman_with_gap": metrics.spearman([table[l]["gap"] for l in have], [table[l][k] for l in have])}
    pairwise = {"oov_byte_share~cuts": None}
    both = [l for l in langs if "oov_byte_share" in table[l] and "cuts" in table[l]]
    pairwise["oov_byte_share~cuts"] = metrics.spearman([table[l]["oov_byte_share"] for l in both], [table[l]["cuts"] for l in both])
    r2 = []
    for name, names in SETS:
        have = [l for l in langs if all(k in table[l] for k in names)]
        if len(have) >= len(names) + 10:
            val, npred, _ = fit(have, table, names)
            r2.append({"set": name, "n": len(have), "r2": val, "adjusted_r2": adj_r2(val, len(have), npred)})
    full = [k for k in ("oov_byte_share", "cuts", "spelled_span_bytes", "compression_advantage", "bpe_bpb", "sharing_deficit", "level")]
    have = [l for l in langs if all(k in table[l] for k in full)]
    val, npred, _ = fit(have, table, full)
    r2.append({"set": "all numeric", "n": len(have), "r2": val, "adjusted_r2": adj_r2(val, len(have), npred)})
    val, npred, _ = fit(have, table, full, script)
    r2.append({"set": "all numeric + script", "n": len(have), "r2": val, "adjusted_r2": adj_r2(val, len(have), npred)})
    val, npred, _ = fit(langs, table, [], script)
    r2.append({"set": "script only", "n": len(langs), "r2": val, "adjusted_r2": adj_r2(val, len(langs), npred)})
    have = [l for l in langs if "oov_byte_share" in table[l] and "cuts" in table[l]]
    _, _, resid = fit(have, table, ["oov_byte_share", "cuts"])
    order_r = np.argsort(resid)
    over = [(have[i], ratio[have[i]], float(resid[i])) for i in order_r[::-1][:10]]
    under = [(have[i], ratio[have[i]], float(resid[i])) for i in order_r[:10]]

    result = {"fanta": args.fanta, "bpe": args.bpe, "overall": overall, "by_level": by_level, "by_script": by_script, "spearman": corr,
              "predictor_correlations": pairwise, "explained_variance": r2,
              "residual_over": over, "residual_under": under,
              "largest_gaps": [(l, ratio[l]) for l in ordered[-10:][::-1]], "smallest_gaps": [(l, ratio[l]) for l in ordered[:10]],
              "per_language": {l: {"fanta": fb[l], "bpe": bb[l], "level": level[l], "script": script[l], **{k: v for k, v in table[l].items() if k not in ("bpe_bpb",)}} for l in langs}}
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)

    print(f"{overall['languages']} languages | pooled FANTA {overall['pooled_fanta']:.4f} BPE {overall['pooled_bpe']:.4f} "
          f"ratio {overall['pooled_ratio']:.3f} | mean ratio {overall['ratio']['mean']:.3f} (min {overall['ratio']['min']:.3f}, max {overall['ratio']['max']:.3f}) "
          f"| gini FANTA {overall['gini_fanta']:.4f} BPE {overall['gini_bpe']:.4f} | FANTA better in {len(overall['languages_where_fanta_better'])} languages")
    print("level  n   FANTA    BPE  mean ratio  median  min    max")
    for lvl, v in by_level.items():
        r = v["ratio"]
        print(f"{lvl:>5} {v['languages']:>3} {v['fanta']:7.4f} {v['bpe']:7.4f}  {r['mean']:9.3f} {r['median']:7.3f} {r['min']:6.3f} {r['max']:6.3f}")
    print("script  n  mean ratio")
    for sc, v in sorted(by_script.items(), key=lambda kv: -kv[1]["ratio"]["mean"]):
        print(f"{sc:>6} {v['languages']:>3} {v['ratio']['mean']:9.3f}")
    print("largest gaps :", ", ".join(f"{l} {r:.2f}" for l, r in result["largest_gaps"]))
    print("smallest gaps:", ", ".join(f"{l} {r:.2f}" for l, r in result["smallest_gaps"]))
    print("spotlight    :", ", ".join(f"{l} {ratio[l]:.2f}" for l in SPOTLIGHT if l in ratio))
    print("Spearman of the gap with each predictor:")
    for k, v in sorted(corr.items(), key=lambda kv: -abs(kv[1]["spearman_with_gap"])):
        print(f"  {k:<24} rho {v['spearman_with_gap']:+.2f}  (n={v['n']})")
    print(f"  oov_byte_share ~ cuts: rho {pairwise['oov_byte_share~cuts']:+.2f}")
    print("Explained variance of the rank-transformed gap:")
    for row in r2:
        print(f"  {row['set']:<34} n={row['n']:<4} R2 {row['r2']:.2f}  adjusted {row['adjusted_r2']:.2f}")
    lg = np.log([ratio[l] for l in langs])
    lnll = np.log([(f["languages"][l]["nats"] / f["languages"][l]["targets"]) / (b["languages"][l]["nats"] / b["languages"][l]["targets"]) for l in langs])
    ladv = np.log([table[l]["compression_advantage"] for l in langs])
    var = float(lg.var())
    decomposition = {"var_log_gap": var, "share_from_loss_per_token": float(np.cov(lg, lnll)[0, 1] / var),
                     "share_from_compression_advantage": float(np.cov(lg, -ladv)[0, 1] / var),
                     "mean_log_loss_per_token_ratio": float(lnll.mean()), "mean_log_compression_advantage": float(ladv.mean())}
    result["decomposition"] = decomposition
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"Exact decomposition log(gap) = log(loss per token ratio) - log(compression advantage): mean loss-per-token ratio {np.exp(decomposition['mean_log_loss_per_token_ratio']):.2f}x, "
          f"mean compression advantage {np.exp(decomposition['mean_log_compression_advantage']):.2f}x; share of the variance of log(gap) from loss per token {decomposition['share_from_loss_per_token']:.2f}, "
          f"from compression advantage {decomposition['share_from_compression_advantage']:.2f}")
    print("gap larger than oov+cuts explain :", ", ".join(f"{l} {r:.2f}" for l, r, _ in over[:8]))
    print("gap smaller than oov+cuts explain:", ", ".join(f"{l} {r:.2f}" for l, r, _ in under[:8]))


if __name__ == "__main__":
    main()
