"""Check that generated figure bodies take colours, sizes, fonts, grids and legends from `latex/house_style.sty`."""

import argparse
import glob
import os
import re
import sys

from scripts.figures import contact_sheet

STYLE_FILE = "latex/house_style.sty"
NEUTRALS = {"black", "white", "gray", "grey", "none"}
THESIS_EXTRA_DIRS = ("morph_loss_curve", "training_data_by_level", "lm_gap_by_level", "lm_per_language", "lm_val_curves")


def palette_names(style_file: str) -> set[str]:
    with open(style_file, encoding="utf-8") as f:
        text = f.read()
    return set(re.findall(r"\\(?:providecolor|colorlet|definecolor)\{(\w+)\}", text)) | set(re.findall(r"\\newcommand\{\\(hs\w+)\}", text))


RULES = (
    ("S1", re.compile(r"(?<![A-Za-z] )(?<![A-Za-z]/)\b(width|height)=([^,\]\n]+)"), "local %s=%s: use the size macros or `hs panel`/`hs minipanel`"),
    ("F1", re.compile(r"((?:x |y )?(?:tick )?label style|title style|legend style|(?:x|y)ticklabel style)\s*=\s*\{[^}]*\bfont=(?!\\fontsize)"), "font in `%s`: the style file sets it"),
    ("G1", re.compile(r"\b(grid=|grid style)"), "local grid (`%s`): the style file sets it"),
    ("L1", re.compile(r"\b(legend style|legend pos)"), "local legend setting (`%s`): the style file places the legend"),
    ("A1", re.compile(r"\b(axis lines|axis x line|axis y line|tick align|major tick length|tick style)"), "local axis/tick setting (`%s`): the style file sets it"),
)
COLOR_TOKEN = re.compile(r"(?:\b(?:fill|draw|color|text)=|\\textcolor\{|\\color\{)([A-Za-z][A-Za-z0-9]*)")


def check(path: str, palette: set[str]) -> list[str]:
    problems = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if "% style-ok" in line:
                continue
            code = line.split("%", 1)[0] if "% " in line else line
            if re.search(r"\\(definecolor|colorlet)\b", code):
                problems.append(f"{path}:{n}: C1 colour definition in a figure body")
            for tok in COLOR_TOKEN.findall(code):
                if tok not in palette and tok not in NEUTRALS:
                    problems.append(f"{path}:{n}: C2 colour `{tok}` is not in the palette of {STYLE_FILE}")
            for rule, rx, msg in RULES:
                for m in rx.finditer(code):
                    if rule == "S1" and "\\textheight" in code:
                        continue
                    shown = m.groups()
                    problems.append(f"{path}:{n}: {rule} " + msg % (shown if rule == "S1" else shown[0]))
    return problems


def thesis_bodies(figures_root: str = "output/figures") -> list[str]:
    paths = []
    for _, rel in contact_sheet.FIGURES:
        if "#" in rel:
            continue
        paths.append(os.path.join(figures_root, rel.removeprefix("figures/")))
    for d in THESIS_EXTRA_DIRS:
        paths += glob.glob(os.path.join(figures_root, d, "fig_*_body.tex"))
    return [p for p in paths if os.path.exists(p)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Check generated figure bodies against the house style.")
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--all", action="store_true", help="Check every fig_*_body.tex under output/figures.")
    args = ap.parse_args()
    palette = palette_names(STYLE_FILE)
    paths = args.paths or (sorted(glob.glob("output/figures/**/fig_*_body.tex", recursive=True)) if args.all else thesis_bodies())
    problems = [p for path in paths for p in check(path, palette)]
    print(f"{len(paths)} figure bodies checked against {STYLE_FILE} ({len(palette)} names)")
    print("\n".join(problems) if problems else "no violations")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
