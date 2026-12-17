"""Render every thesis figure with the thesis preamble into one contact sheet; needs `tectonic`."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile

# (label, path of the \input-able body in the project), in thesis order
FIGURES = (
    ("Ch. token tax: parity by resource level", "figures/tikz_token_tax/resource_level/fig_resource_level_body.tex"),
    ("Ch. token tax: API cost", "figures/tikz_token_tax/api_cost/fig_api_cost_body.tex"),
    ("Ch. token tax: indigenous panel (vs English)", "figures/tikz_token_tax/indigenous_panel/parity_vs_en/fig_indigenous_panel_parity_vs_en_body.tex"),
    ("Ch. token tax: indigenous panel (vs Spanish)", "figures/tikz_token_tax/indigenous_panel/parity_vs_es/fig_indigenous_panel_parity_vs_es_body.tex"),
    ("Ch. token tax: heatmap", "figures/tikz_token_tax/heatmap/fig_heatmap_body.tex"),
    ("Ch. token tax: unknown-token share", "figures/tikz_token_tax/unk_share/fig_unk_share_body.tex"),
    ("Ch. FANTa: architecture diagram", "figures/tikz/fanta_frontier_predictor/fig_fanta_frontier_predictor_body.tex"),
    ("Ch. FANTa: training data by level", "figures/training_data_by_level/fig_training_data_by_level_body.tex"),
    ("Ch. evaluating FANTa: parity by resource level", "figures/tikz_with_fanta/resource_level/fig_resource_level_body.tex"),
    ("Ch. evaluating FANTa: cost", "figures/tikz/fanta_api_cost/fig_fanta_api_cost_body.tex"),
    ("Ch. language models: byte fallback diagram", "figures/tikz/downstream_lm_byte_fallback/fig_downstream_lm_byte_fallback_body.tex"),
    ("Ch. discussion: morphology loss curve", "figures/morph_loss_curve/fig_morph_loss_curve_body.tex"),
)



def preamble_pieces(main_tex: str) -> tuple[str, str]:
    """Return (colour definitions, tikz/pgfplots setup) cut from the thesis main.tex."""
    colours = "\n".join(l for l in main_tex.splitlines() if re.match(r"\s*\\(definecolor|colorlet)\{", l))
    start = main_tex.index(r"\usepackage{tikz}")
    end = main_tex.index("% PLACEHOLDERS")
    return colours, main_tex[start:end].rsplit("% ====", 1)[0]


def inline_body(chapter_path: str, marker: str) -> str:
    """First tikzpicture of a chapter that contains `marker`."""
    with open(chapter_path, encoding="utf-8") as f:
        text = f.read()
    for m in re.finditer(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", text, re.S):
        if marker in m.group(0):
            return m.group(0)
    raise ValueError(f"no tikzpicture with {marker!r} in {chapter_path}")


def build(project: str, out_pdf: str, extras: list[str], house_style: str | None, replace: list[str] | None = None,
          figures_root: str | None = None) -> list[str]:
    with open(os.path.join(project, "main.tex"), encoding="utf-8") as f:
        colours, setup = preamble_pieces(f.read())
    work = tempfile.mkdtemp(prefix="contact_sheet_")
    os.symlink(os.path.abspath(figures_root or os.path.join(project, "figures")), os.path.join(work, "figures"))
    shutil.copy(house_style or os.path.join(project, "house_style.sty"), os.path.join(work, "house_style.sty"))
    entries = []  # (label, tex snippet that draws the figure)
    swaps = dict(item.partition("=")[::2] for item in (replace or []))
    for label, rel in FIGURES:
        swapped = next((new for key, new in swaps.items() if key in label), None)
        if swapped:
            entries.append((label + " [regenerated]", rf"\input{{{os.path.abspath(swapped)}}}"))
            continue
        path, _, marker = rel.partition("#")
        full = os.path.join(project, path)
        if not os.path.exists(full):
            continue
        entries.append((label, inline_body(full, marker) if marker else rf"\input{{{rel}}}"))
    for item in extras:
        label, _, path = item.partition("=")
        entries.append((label, rf"\input{{{os.path.abspath(path)}}}"))
    with open(os.path.join(work, "house_style.sty"), encoding="utf-8") as f:
        v2 = "House style v2" in f.read()
    if v2:  # the style file owns the palette and pgfplots settings: main.tex must not redefine them
        colours = colours.replace(r"\definecolor", r"\providecolor")
        cut = setup.find("\\pgfplotsset{\n  every axis")
        setup = setup[:cut] if cut > 0 else setup
    head = "\n".join([
        r"\documentclass[fontsize=11pt]{scrbook}", r"\usepackage[a4paper,top=34mm,left=31mm,right=31mm]{geometry}",
        r"\usepackage{amsmath,graphicx,float,subcaption,array}", r"\usepackage{house_style}", colours, setup,
        r"\newcommand{\tbd}{\textcolor{gray}{--}}", r"\begin{document}", r"\pagestyle{empty}"])
    skipped = []
    keep = list(entries)
    for _ in range(len(entries) + 1):  # drop the figures that break the build, one by one
        body = "\n".join(rf"\begin{{figure}}[H]\centering{snippet}\par\smallskip{{\scriptsize\textsf{{{label}}}}}\end{{figure}}"
                         + ("\n\\clearpage" if i % 2 == 1 else "") for i, (label, snippet) in enumerate(keep))
        with open(os.path.join(work, "sheet.tex"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + body + "\n\\end{document}\n")
        run = subprocess.run(["tectonic", "-X", "compile", "sheet.tex", "--outdir", work, "--keep-logs"], cwd=work, capture_output=True, text=True)
        if run.returncode == 0:
            break
        err = run.stderr + run.stdout
        bad = next((lab for lab, snip in keep if re.search(re.escape(snip.replace("\\input{", "").rstrip("}").split("/")[-1][:40]), err)), None)
        if bad is None:
            raise RuntimeError("build failed and the failing figure could not be identified:\n" + err[-1500:])
        skipped.append(bad)
        keep = [(l, s) for l, s in keep if l != bad]
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    shutil.copy(os.path.join(work, "sheet.pdf"), out_pdf)
    return skipped


def main() -> None:
    p = argparse.ArgumentParser(description="Render a contact sheet of all thesis figures.")
    p.add_argument("--project", required=True, help="LaTeX project folder.")
    p.add_argument("--out", default="latex/style_check/contact_sheet.pdf")
    p.add_argument("--extra", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--house-style", default=None)
    p.add_argument("--replace", action="append", default=[], metavar="LABEL-PART=PATH",
                   help="Draw the figure whose label contains LABEL-PART from PATH.")
    args = p.parse_args()
    skipped = build(args.project, args.out, args.extra, args.house_style, args.replace)
    print(f"wrote {args.out}" + (f"; left out (did not compile): {skipped}" if skipped else ""))


if __name__ == "__main__":
    main()
