"""Full-page dot plot of per-language held-out bits per byte of the BPE and FANTA models."""

import argparse
import json
import os

OUT_DIR = "output/figures/lm_per_language"


def rows(path: str) -> list[tuple[str, int, float, float]]:
    """Return (code, level, bpe, fanta) sorted by level then code; languages without a level go last."""
    with open(path, encoding="utf-8") as f:
        per = json.load(f)["per_language"]
    key = lambda kv: (6 if kv[1]["level"] is None else kv[1]["level"], kv[0])  # noqa: E731
    return [(code, -1 if v["level"] is None else v["level"], v["bpe"], v["fanta"]) for code, v in sorted(per.items(), key=key)]


def figure_body(data: list[tuple[str, int, float, float]]) -> str:
    labels = [f"{code}-{'x' if lvl < 0 else lvl}" for code, lvl, *_ in data]
    coords = lambda col: " ".join(f"({row[col]:.4f},{lab})" for row, lab in zip(data, labels))  # noqa: E731
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    height=0.80\textheight, y dir=reverse,",
        r"    symbolic y coords={%s}, ytick=data, yticklabel style={font=\fontsize{4.6}{5}\selectfont}," % ",".join(labels),
        r"    xlabel={Held-out bits per byte (lower is better)}, xmajorgrids, ymajorgrids=false, enlarge y limits=0.01,",
        r"]",
        *[r"\addplot[color=colRef!60, very thin, forget plot] coordinates {(%.4f,%s) (%.4f,%s)};" % (row[2], lab, row[3], lab) for row, lab in zip(data, labels)],
        r"\addplot[hs bpe, only marks, mark size=1.1pt] coordinates {%s};" % coords(2),
        r"\addlegendentry{BPE}",
        r"\addplot[hs ours, only marks, mark size=1.1pt] coordinates {%s};" % coords(3),
        r"\addlegendentry{FANTa}",
        r"\end{axis}",
        r"\end{tikzpicture}",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Per-language held-out bits-per-byte dot plot of BPE and FANTA.")
    p.add_argument("--gap-json", default="output/results/gap_by_language.json")
    args = p.parse_args()
    data = rows(args.gap_json)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fig_lm_per_language_body.tex"), "w", encoding="utf-8") as f:
        f.write(figure_body(data))
    print(f"{len(data)} languages; levels {sorted({lvl for _, lvl, *_ in data})}")


if __name__ == "__main__":
    main()
