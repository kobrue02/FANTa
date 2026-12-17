"""Box plots of the per-language FANTA/BPE bits-per-byte ratio by resource level, and the summary table."""

import argparse
import json
import os

from scripts.figures.common import tikz
from scripts import constants

LEVELS = constants.LEVELS

OUT_DIR = "output/figures/lm_gap_by_level"


def by_level(path: str) -> dict[int, list[float]]:
    with open(path, encoding="utf-8") as f:
        per = json.load(f)["per_language"]
    out: dict[int, list[float]] = {lvl: [] for lvl in LEVELS}
    for v in per.values():
        if v.get("level") is not None:
            out[v["level"]].append(v["fanta"] / v["bpe"])
    return out


def figure_body(groups: dict[int, list[float]]) -> str:
    stats = {lvl: tikz.boxplot_stats(v) for lvl, v in groups.items() if v}
    lo = min(min(s["whisker_lo"], *s["outliers"]) if s["outliers"] else s["whisker_lo"] for s in stats.values())
    hi = max(max(s["whisker_hi"], *s["outliers"]) if s["outliers"] else s["whisker_hi"] for s in stats.values())
    ymin, ymax = min(1.0, lo) - 0.05, hi + 0.05
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    boxplot/draw direction=y, ymin=%.2f, ymax=%.2f," % (ymin, ymax),
        r"    xtick={%s}, xticklabels={%s}," % (",".join(str(i + 1) for i in range(len(stats))),
                                               ",".join("{%d\\\\{\\tiny(%d lang.)}}" % (lvl, len(groups[lvl])) for lvl in stats)),
        r"    xticklabel style={align=center}, xlabel={Linguistic resource level (Joshi et al.\ 2020)},",
        r"    ylabel={Bits per byte relative to BPE},",
        r"]",
    ]
    for i, (lvl, s) in enumerate(stats.items()):
        outliers = " ".join(f"(0,{v:.4f})" for v in s["outliers"])
        lines.append(r"\addplot+[hs box ours, solid, boxplot prepared={median=%.4f,upper quartile=%.4f,lower quartile=%.4f,upper whisker=%.4f,lower whisker=%.4f}] coordinates {%s};"
                     % (s["median"], s["q3"], s["q1"], s["whisker_hi"], s["whisker_lo"], outliers))
    lines += [r"\addplot[hs ref, color=colBpe, forget plot] coordinates {(0.4,1) (%.1f,1)};" % (len(stats) + 0.6),
              r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(lines)


def summary_table(fanta: str | None, bpe: str | None) -> str:
    def row(label: str, path: str | None) -> str:
        if not path or not os.path.exists(path):
            return f"{label} & \\tbd{{}} & \\tbd{{}} & \\tbd{{}} & \\tbd{{}} \\\\"
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return (f"{label} & {d['pooled_bits_per_byte']:.3f} & {d['mean_bits_per_byte']:.3f} & {d['max_over_min']:.2f} & {d['gini']:.3f} \\\\")
    return "\n".join([r"\begin{tabular}{lrrrr}", r"\toprule",
                      r"Tokenizer & Pooled bits/byte & Mean over languages & Worst/best & Gini \\", r"\midrule",
                      row("BPE (128k)", bpe), row("FANTa", fanta), r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    p = argparse.ArgumentParser(description="Bits-per-byte gap between FANTA and BPE by resource level.")
    p.add_argument("--gap-json", default="output/results/gap_by_language.json")
    p.add_argument("--fanta", default=None, help="Combined FANTA bits-per-byte file.")
    p.add_argument("--bpe", default=None, help="Combined BPE bits-per-byte file.")
    args = p.parse_args()
    groups = by_level(args.gap_json)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fig_lm_gap_by_level_body.tex"), "w", encoding="utf-8") as f:
        f.write(figure_body(groups))
    with open(os.path.join(OUT_DIR, "fig_lm_summary_table_body.tex"), "w", encoding="utf-8") as f:
        f.write(summary_table(args.fanta, args.bpe))
    print("level  languages  q1     median q3     share of languages with FANTA worse than BPE")
    for lvl in LEVELS:
        v = groups[lvl]
        if v:
            s = tikz.boxplot_stats(v)
            print(f"{lvl:>5} {len(v):>9}  {s['q1']:.3f}  {s['median']:.3f}  {s['q3']:.3f}  {sum(x > 1 for x in v) / len(v):.0%}")


if __name__ == "__main__":
    main()
