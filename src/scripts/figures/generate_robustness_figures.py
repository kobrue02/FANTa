"""Figures and tables of the robustness tests, from the summaries in `output/results/robustness/`."""

import argparse
import json
import math
import os
import statistics
from scripts import constants

OUT = "output/figures/robustness"
FINAL, CONTROL = "m5_a0.2", "m0_a0.2"

SEEDS = "output/results/robustness/seeds_259.json"
ABLATION = "output/results/robustness/ablation_259.json"
COMPARISON = "output/results/all_tokenizers_comparison.json"


def load(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write(name: str, text: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", os.path.join(out_dir, name))



def mean_sd(values: list[float], digits: int = 3) -> str:
    v = [x for x in values if not math.isnan(x)]
    if not v:
        return "--"
    return f"{statistics.fmean(v):.{digits}f} $\\pm$ {statistics.stdev(v):.{digits}f}" if len(v) > 1 else f"{v[0]:.{digits}f}"


def rng(values: list[float], digits: int = 1) -> str:
    return f"{min(values):.{digits}f}--{max(values):.{digits}f}" if values else "--"


REFERENCES = (("bpe", "BPE"), ("superbpe", "SuperBPE"))


def reference_rows(comparison: str, languages_file: str) -> dict[str, dict[str, float]]:
    """The baselines' numbers on the same languages as the seed rows."""
    from scripts.robustness.tokenizer_runs import restrict, run_row

    with open(languages_file, encoding="utf-8") as f:
        stems = {l.strip() for l in f if l.strip() and not l.startswith("#")}
    data = load(comparison)  # keyed by stem (afr_Latn), unlike the seeds' tok_eval results (canonical keys)
    return {k: run_row(restrict(data[k], stems)) for k, _ in REFERENCES if k in data}


def seeds_table(rows: dict[str, dict[str, float]], reference: dict[str, dict[str, float]] | None = None) -> str:
    """One line per model group with mean and sd over seeds (range for parity spread), then the baselines."""
    groups = [("FANTa (final: $\\lambda_{morph}=5$)", f"{FINAL}_s"), ("FANTa without the morphology term", f"{CONTROL}_s")]
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Tokenizer & Seeds & Compression & Gini & Parity spread & P95/P5 \\", r"\midrule"]
    for label, prefix in groups:
        rs = [v for k, v in sorted(rows.items()) if k.startswith(prefix)]
        if rs:
            lines.append(f"{label} & {len(rs)} & {mean_sd([r['compression'] for r in rs], 2)} & {mean_sd([r['gini'] for r in rs])} & "
                         f"{rng([r['spread'] for r in rs])} & {mean_sd([r['p95_p5'] for r in rs], 2)} \\\\")
    if reference:
        lines.append(r"\midrule")
        for key, label in REFERENCES:
            if key in reference:
                r = reference[key]
                lines.append(f"{label} & 1 & {r['compression']:.2f} & {r['gini']:.3f} & {r['spread']:.1f} & {r['p95_p5']:.2f} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def ablation_table(rows: dict[str, dict[str, float]]) -> str:
    """Loss-term ablation, one row per training seed."""
    variants = [("Full objective", [f"{FINAL}_s0", f"{FINAL}_s1"]), ("Anchor term only", [f"{FINAL}_anchor_only_s{s}" for s in (0, 1)]),
                ("Gini term only", [f"{FINAL}_gini_only_s{s}" for s in (0, 1)]), ("Neither", [f"{FINAL}_neither_s{s}" for s in (0, 1)])]
    lines = [r"\begin{tabular}{llrrr}", r"\toprule", r"Variant & Seed & Compression & Gini & Parity spread \\", r"\midrule"]
    groups = []
    for label, tags in variants:
        group = [(seed, rows[t]) for seed, t in enumerate(tags) if t in rows]
        if group:
            groups.append([f"{label if i == 0 else ''} & {seed} & {r['compression']:.2f} & {r['gini']:.3f} & {r['spread']:.1f} \\\\"
                           for i, (seed, r) in enumerate(group)])
    for i, g in enumerate(groups):
        lines += ([r"\addlinespace"] if i else []) + g
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])



def gap_intervals_figure(res: dict) -> str:
    """Per-language FANTA/BPE bits-per-byte ratio with 95% interval, sorted by ratio."""
    items = sorted(((v["gap"], v["ci95"]) for v in res["languages"].values()), key=lambda t: t[0])
    pts = " ".join("(%d,%.4f) += (0,%.4f) -= (0,%.4f)" % (i + 1, g, hi - g, g - lo) for i, (g, (lo, hi)) in enumerate(items))
    pooled = res["pooled_gap"]
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    xlabel={Languages, sorted by the ratio}, ylabel={Bits per byte, FANTa / BPE},",
        r"    xmin=0, xmax=%d, xtick=\empty, ymin=0.9," % (len(items) + 1),
        r"]",
        r"\addplot[hs ref, forget plot] coordinates {(0,1) (%d,1)};" % (len(items) + 1),
        r"\addplot[hs ours, only marks, mark size=1.1pt, error bars/.cd, y dir=both, y explicit, error bar style={line width=0.4pt}] coordinates {%s};" % pts,
        r"\addlegendentry{Language (95\% interval)}",
        r"\addplot[hs ref, densely dotted, color=colBpe] coordinates {(0,%.4f) (%d,%.4f)};" % (pooled["gap"], len(items) + 1, pooled["gap"]),
        r"\addlegendentry{Pooled (%.3f; %.3f--%.3f)}" % (pooled["gap"], *pooled["ci95"]),
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def gap_by_level_figure(res: dict) -> str:
    """Mean ratio per resource level with its 95% interval."""
    lv = res["mean_gap_by_level"]
    pts = " ".join("(%s,%.4f) += (0,%.4f) -= (0,%.4f)" % (k, v["mean_gap"], v["ci95"][1] - v["mean_gap"], v["mean_gap"] - v["ci95"][0]) for k, v in sorted(lv.items()))
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    xlabel={Resource level}, ylabel={Mean bits per byte, FANTa / BPE}, xmin=-0.5, xmax=%.1f, xtick={%s}, ymin=1,"
        % (len(lv) - 0.5, ",".join(sorted(lv))),
        r"]",
        r"\addplot[hs ours, error bars/.cd, y dir=both, y explicit] coordinates {%s};" % pts,
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])



def flores_table(res: dict) -> str:
    """Gini and spread of the bits per FLORES+ sentence for both models, with bootstrap intervals."""
    ps, pb = res["per_sentence"], res["per_byte_same_sentences"]
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    return "\n".join([
        r"\begin{tabular}{lrrr}", r"\toprule", r" & BPE & FANTa & Difference \\", r"\midrule",
        f"Gini of bits per sentence & {ps['gini_bpe']:.3f} & {ps['gini_fanta']:.3f} & {ps['gini_fanta'] - ps['gini_bpe']:+.3f} {ci(ps['gini_diff_ci95'])} \\\\",
        f"Spread of bits per sentence & {ps['spread_bpe']:.2f} & {ps['spread_fanta']:.2f} & \\\\",
        f"Gini of bits per byte, same sentences & {pb['gini_bpe']:.3f} & {pb['gini_fanta']:.3f} & {pb['gini_fanta'] - pb['gini_bpe']:+.3f} \\\\",
        r"\midrule",
        f"Ratio of bits per sentence, FANTa over BPE (pooled) & & & {res['pooled_ratio']:.2f} \\\\",
        f"Median ratio over languages & & & {res['median_ratio']:.2f} \\\\",
        f"Languages with a ratio above 1 & & & {round(res['share_ratio_above_1'] * res['n_languages'])} of {res['n_languages']} \\\\",
        r"\bottomrule", r"\end{tabular}"])



def decomposition_figure(res: dict) -> str:
    """Excess bits per byte of FANTA over BPE per resource level, split into OOV and in-vocabulary parts."""
    lv = res["summary"]["by_level"]
    keys = sorted(lv)
    oov = " ".join("(%s,%.4f)" % (k, lv[k]["excess_oov"]) for k in keys)
    inv = " ".join("(%s,%.4f)" % (k, lv[k]["excess_in_vocab"]) for k in keys)
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    ybar stacked, bar width=0.5cm, xlabel={Resource level}, ylabel={Excess bits per byte over BPE}, xtick={%s}, symbolic x coords={%s}, enlarge x limits=0.12,"
        % (",".join(keys), ",".join(keys)),
        r"]",
        r"\addplot[hs bar ours] coordinates {%s};" % oov,
        r"\addlegendentry{Out-of-vocabulary text}",
        r"\addplot[hs bar bpe] coordinates {%s};" % inv,
        r"\addlegendentry{In-vocabulary text}",
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def main() -> None:
    p = argparse.ArgumentParser(description="Figures and tables of the robustness tests.")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("seeds")
    for name in ("bootstrap", "flores", "decomposition"):
        q = sub.add_parser(name)
        q.add_argument("--scale", default="2p6b", choices=["mid", "2p6b"])
    args = p.parse_args()
    if args.action == "seeds":
        write("table_seeds_body.tex", seeds_table(load(SEEDS), reference_rows(COMPARISON, constants.BOUQUET_STEMS)), OUT)
        write("table_ablation_body.tex", ablation_table(load(ABLATION)), OUT)
        return
    fname = {"bootstrap": "bpb_bootstrap", "flores": "flores_bits", "decomposition": "gap_decomposition"}[args.action]
    res = load(f"output/results/robustness/{args.scale}/{fname}.json")
    if args.action == "bootstrap":
        write("fig_gap_intervals_body.tex", gap_intervals_figure(res), OUT)
        if "mean_gap_by_level" in res:
            write("fig_gap_by_level_body.tex", gap_by_level_figure(res), OUT)
    elif args.action == "flores":
        write("table_flores_bits_body.tex", flores_table(res), OUT)
    else:
        write("fig_gap_decomposition_body.tex", decomposition_figure(res), OUT)


if __name__ == "__main__":
    main()
