"""API-cost boxplots per resource level for tokenizers priced at one fixed per-token rate."""

import argparse
import json
import math
import os

from common.data.languages import lang2tax
from scripts.figures import generate_tikz_figures as gtf
from scripts.figures.generate_tikz_figures import Models, ProviderPanel
from scripts.figures.common import tikz
from scripts import constants

_DISPLAY = {"bpe": "BPE", "fanta": "FANTa", "parity_bpe": "Parity-aware BPE", "superbpe": "SuperBPE"}
LOW_LEVELS, HIGH_LEVELS = constants.LOW_LEVELS, constants.HIGH_LEVELS
_SERIES_COLOR = {"fanta": "colFanta", "bpe": "colBpe", "superbpe": "colSuperbpe", "parity_bpe": "colParity"}  # semantic names of house_style.sty

INPUT = "output/results/all_tokenizers_comparison.json"
SYSTEMS = "bpe,fanta"
PRICE = 1.0
REFERENCE_WORDS = 1_000_000
OUTPUT_DIR = "output/figures/tikz/fanta_api_cost"


def load_models(paths: list[str]) -> Models:
    """Merge the model entries of several results JSONs; a later file wins on a name clash."""
    models: Models = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        models.update({k: v for k, v in data.items() if not k.startswith("_") and isinstance(v, dict)})
    return models


def fixed_price_panels(models: Models, systems: list[str], price: float) -> list[ProviderPanel]:
    """One panel per system at the same USD per 1M input tokens."""
    missing = [s for s in systems if s not in models]
    if missing:
        raise KeyError(f"not in the results: {missing}")
    return [{"key": s, "display": _DISPLAY.get(s, gtf.short_name(s)), "input": price,
             "color": gtf._FAMILY_RGB[gtf.family_of(s)]} for s in systems]


def group_stats(by_level: dict[int, list[float]]) -> dict[str, float | bool]:
    """Medians per level, whisker ranges of levels 0-2 and 3-5, and the priciest language relative to the level-5 median."""
    low = [c for lvl in LOW_LEVELS for c in by_level.get(lvl, [])]
    high = [c for lvl in HIGH_LEVELS for c in by_level.get(lvl, [])]
    stats_low, stats_high = tikz.boxplot_stats(low), tikz.boxplot_stats(high)
    spread = lambda s: math.log(s["whisker_hi"] / s["whisker_lo"])  # noqa: E731
    med = {lvl: tikz.boxplot_stats(v)["median"] for lvl, v in by_level.items() if v}
    l5 = med.get(5)
    medians_low = [med[lvl] for lvl in LOW_LEVELS if lvl in med]
    medians_high = [med[lvl] for lvl in HIGH_LEVELS if lvl in med]
    return {
        **{f"median_L{lvl}": m for lvl, m in sorted(med.items())},
        "spread_low": spread(stats_low), "spread_high": spread(stats_high),
        "spread_ratio": spread(stats_low) / spread(stats_high) if spread(stats_high) else float("inf"),
        "max_over_L5_median": max(low + high) / l5 if l5 else float("nan"),
        "levels_separated": min(medians_low) > max(medians_high),
    }


def render_stats(panels: list[ProviderPanel], by_panel: dict[str, dict[int, list[float]]]) -> str:
    lines = [f"{'system':18s} " + " ".join(f"{'L' + str(lvl):>8s}" for lvl in range(6)) + "   spread0-2 spread3-5 ratio  max/L5med  separated"]
    for p in panels:
        s = group_stats(by_panel[p["key"]])
        meds = " ".join(f"{s.get(f'median_L{lvl}', float('nan')):8.3f}" for lvl in range(6))
        lines.append(f"{p['display']:18s} {meds}   {s['spread_low']:9.2f} {s['spread_high']:9.2f} {s['spread_ratio']:5.2f}  "
                     f"{s['max_over_L5_median']:9.1f}  {s['levels_separated']}")
    return "\n".join(lines)


def gen_fanta_cost_tex(panels: list[ProviderPanel], by_panel: dict[str, dict[int, list[float]]], out_dir: str) -> str:
    """Boxplots per resource level, one subplot per system on one shared log axis."""
    all_vals = [c for p in panels for vals in by_panel[p["key"]].values() for c in vals]
    ymin, ymax = tikz.log_ymin_ymax(all_vals)
    levels = sorted({lvl for p in panels for lvl in by_panel[p["key"]]})
    preamble = [r"\documentclass{standalone}", r"\usepackage{house_style}"]  # palette and styles live in the style file
    colors = {p["key"]: _SERIES_COLOR.get(p["key"], "otherCol") for p in panels}
    body = []
    for i, panel in enumerate(panels):
        col = colors[panel["key"]]
        xlabel = [r"    xlabel={Linguistic resource level (Joshi et al. 2020)},"] if i >= len(panels) - 2 else []
        body += [
            r"\begin{minipage}[t]{0.48\linewidth}", r"\centering", r"\begin{tikzpicture}", r"\begin{axis}[",
            r"    boxplot/draw direction=y, hs minipanel,",
            r"    ymode=log, ymin=%g, ymax=%g," % (ymin, ymax),
            r"    title={%s}," % gtf.esc(panel["display"]),
            r"    xtick={%s}," % ",".join(str(j + 1) for j in range(len(levels))),
            r"    xticklabels={%s}," % ",".join(str(lvl) for lvl in levels),
            *xlabel,
            r"    ylabel={Cost (USD)},",
            *tikz.log_ytick_opts(ymin, ymax),
            r"]",
        ]
        for lvl in levels:
            vals = by_panel[panel["key"]].get(lvl, [])
            if not vals:
                continue
            st = tikz.boxplot_stats(vals)
            outliers = " ".join(f"(0,{v:.6f})" for v in st["outliers"])  # x is relative to the auto-advancing box
            body.append(
                r"\addplot+[solid, boxplot prepared={median=%.6f,upper quartile=%.6f,lower quartile=%.6f,"
                r"upper whisker=%.6f,lower whisker=%.6f},hs box=%s] coordinates {%s};"
                % (st["median"], st["q3"], st["q1"], st["whisker_hi"], st["whisker_lo"], col, outliers)
            )
        body += [r"\end{axis}", r"\end{tikzpicture}", r"\end{minipage}"]
        body.append(r"\hfill" if i % 2 == 0 else r"\\[0.5cm]")
    full_tex, _ = tikz.write_standalone_and_body("fanta_api_cost", preamble, body, out_dir)
    tikz.assert_well_formed(full_tex, "fig_fanta_api_cost.tex", expected_tikzpictures=len(panels))
    return full_tex


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="API-cost boxplots by resource level at one fixed token price.")
    return p


def main(argv: list[str] | None = None) -> None:
    build_arg_parser().parse_args(argv)
    models = load_models(INPUT.split(","))
    panels = fixed_price_panels(models, [s.strip() for s in SYSTEMS.split(",")], PRICE)
    codes = sorted({c for p in panels for c in models[p["key"]]["token_parity"]})
    levels, unresolved = lang2tax.load_resource_levels(codes)
    by_panel = tikz.panel_costs_by_level(models, panels, levels, REFERENCE_WORDS)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    gen_fanta_cost_tex(panels, by_panel, OUTPUT_DIR)
    print(f"{len(levels)} languages with a resource level ({len(unresolved)} unresolved, left out); "
          f"{REFERENCE_WORDS:,} English-equivalent words at ${PRICE} per 1M tokens\n")
    print(render_stats(panels, by_panel))


if __name__ == "__main__":
    main()
