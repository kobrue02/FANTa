"""Plot and tabulate the out-of-vocabulary share against FANTA's lookup vocabulary size."""

import argparse
import json
import os

RULES = (("balanced", "Balanced (final)"), ("unconstrained", "Unconstrained"), ("equal_share", "Equal share"), ("fair", "Fair"))
TICKS = (32000, 64000, 128000, 256000, 512000)

OUT_DIR = "output/figures/vocab_size_oov"


def series(rows: list[dict], rule: str, key: str) -> list[tuple[int, float]]:
    return sorted((r["size"], 100 * r[key]) for r in rows if r["allocation"] == rule and key in r)


def figure_body(rows: list[dict]) -> str:
    held = series(rows, "balanced", "heldout_oov_byte_share")
    bouq = series(rows, "balanced", "bouquet_oov_byte_share")
    coords = lambda pts: " ".join("(%d,%.1f)" % p for p in pts)  # noqa: E731
    final = dict(held)[128000]
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    xmode=log, log basis x=2, xlabel={Vocabulary size (entries)}, ylabel={Out-of-vocabulary bytes (\%)},",
        r"    xmin=28000, xmax=580000, ymin=0, ymax=80, ytick={0,20,40,60,80},",
        r"    xtick={%s}, xticklabels={%s}, minor x tick num=0," % (",".join(map(str, TICKS)), ",".join(f"{t // 1000}k" for t in TICKS)),
        r"    legend columns=2,",
        r"]",
        r"\addplot[hs ours] coordinates {%s};" % coords(held),
        r"\addlegendentry{Held-out documents}",
        r"\addplot[hs ours, densely dashed] coordinates {%s};" % coords(bouq),
        r"\addlegendentry{BOUQuET sentences}",
        r"\node[font=\scriptsize, anchor=north east, inner sep=3pt] at (axis cs:128000,%.1f) {%.1f\%%};" % (final - 3, final),
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def table_body(rows: list[dict]) -> str:
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Rule & Entries & Held-out tokens (\%) & Held-out bytes (\%) & BOUQuET bytes (\%) \\", r"\midrule"]
    groups = []
    for rule, label in RULES:
        rs = sorted((r for r in rows if r["allocation"] == rule), key=lambda r: r["size"])
        if rs:
            groups.append([f"{label} & {r['size'] // 1000}k & {100 * r['heldout_oov_token_share']:.1f} & {100 * r['heldout_oov_byte_share']:.1f} & "
                           f"{100 * r['bouquet_oov_byte_share']:.1f} \\\\" for r in rs])
    for i, g in enumerate(groups):
        lines += (["\\midrule"] if i else []) + g
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    p = argparse.ArgumentParser(description="Plot OOV share against FANTA vocabulary size.")
    p.add_argument("--json", default="output/results/robustness/vocab_sizes.json")
    args = p.parse_args()
    with open(args.json, encoding="utf-8") as f:
        rows = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, text in (("fig_vocab_size_oov_body.tex", figure_body(rows)), ("table_vocab_size_oov_body.tex", table_body(rows))):
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            f.write(text)
    held = dict(series(rows, "balanced", "heldout_oov_byte_share"))
    print(f"{len(rows)} cells; balanced held-out bytes: " + ", ".join(f"{k // 1000}k {v:.1f}%" for k, v in sorted(held.items())))


if __name__ == "__main__":
    main()
