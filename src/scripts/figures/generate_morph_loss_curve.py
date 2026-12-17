"""Training curve of the morphology term of the final FANTA tokenizer run, averaged over step bins."""

import argparse
import csv
import os

OUT_DIR = "output/figures/morph_loss_curve"


def binned(path: str, width: int) -> list[tuple[float, float]]:
    """Return (mean step, mean loss) per bin of `width` steps."""
    bins: dict[int, list[tuple[int, float]]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["train/morph_loss"] in ("", None):
                continue
            step = int(float(row["_step"]))
            bins.setdefault(step // width, []).append((step, float(row["train/morph_loss"])))
    return [(sum(s for s, _ in v) / len(v), sum(x for _, x in v) / len(v)) for _, v in sorted(bins.items())]


def figure_body(points: list[tuple[float, float]]) -> str:
    coords = " ".join("(%d,%.3f)" % (round(s), x) for s, x in points)
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    xlabel={Training step}, ylabel={Morphology loss $\mathcal{L}_{\text{morph}}$},",
        r"    xmin=0, xmax=20000, scaled x ticks=false, xtick={0,5000,10000,15000,20000}, xticklabels={0,5k,10k,15k,20k},",
        r"]",
        r"\addplot[hs ours, mark=none] coordinates {%s};" % coords,
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def main() -> None:
    p = argparse.ArgumentParser(description="Training curve of the morphology loss term.")
    p.add_argument("--csv", default="output/results/morph/morph_loss_curve.csv")
    p.add_argument("--bin", type=int, default=250)
    args = p.parse_args()
    points = binned(args.csv, args.bin)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fig_morph_loss_curve_body.tex"), "w", encoding="utf-8") as f:
        f.write(figure_body(points))
    print(f"{len(points)} points, first {points[0][1]:.3f}, last {points[-1][1]:.3f}")


if __name__ == "__main__":
    main()
