"""TikZ helpers shared by the figure generators."""

import math
import os
from collections import Counter, defaultdict
from typing import Any, TypedDict

import numpy as np

from common.data.languages import lang2tax

# Shared shapes.
Row = dict[str, Any]

Rows = list[Row]

Model = dict[str, Any]

Models = dict[str, Model]

Families = list[str]


class ProviderPanel(TypedDict):
    key: str
    display: str
    input: float
    color: tuple[int, int, int]


class BoxplotStats(TypedDict):
    median: float
    q1: float
    q3: float
    whisker_lo: float
    whisker_hi: float
    outliers: list[float]


def write_standalone_and_body(
    name: str, preamble_lines: list[str], body_lines: list[str], out_dir: str
) -> tuple[str, str]:
    """Write fig_<name>_body.tex and return the standalone doc for validation only (not written)."""
    full_tex = "\n".join(preamble_lines + [r"\begin{document}"] + body_lines + [r"\end{document}"])
    body_tex = "\n".join(body_lines)
    with open(os.path.join(out_dir, f"fig_{name}_body.tex"), "w", encoding="utf-8") as f:
        f.write(body_tex)
    return full_tex, body_tex


def resource_levels_and_means(
    rows: Rows, models: Models
) -> tuple[dict[str, int], list[str], list[int], "Counter[int]", dict[int, dict[int, float]]]:
    """Return (levels, unresolved, present_levels, counts, row_level_means) with each row's mean token_parity per level."""
    all_codes = set()
    for m in models.values():
        all_codes.update(m["token_parity"].keys())
    levels, unresolved = lang2tax.load_resource_levels(sorted(all_codes))
    counts = Counter(levels.values())
    present_levels = sorted(counts)

    row_level_means = {}
    for r in rows:
        tp = models[r["name"]]["token_parity"]
        by_level = defaultdict(list)
        for lang, lvl in levels.items():
            v = tp.get(lang)
            if v is not None:
                by_level[lvl].append(v)
        row_level_means[r["idx"]] = {
            lvl: sum(vals) / len(vals) for lvl, vals in by_level.items() if vals
        }
    return levels, unresolved, present_levels, counts, row_level_means


def boxplot_stats(values: list[float]) -> BoxplotStats:
    """Tukey five-number summary with 1.5*IQR whiskers, plus the outliers."""
    arr = np.array(sorted(values))
    q1, median, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inliers = arr[(arr >= lo_fence) & (arr <= hi_fence)]
    whisker_lo = float(inliers.min()) if len(inliers) else float(arr.min())
    whisker_hi = float(inliers.max()) if len(inliers) else float(arr.max())
    outliers = arr[(arr < whisker_lo) | (arr > whisker_hi)]
    return {
        "median": float(median), "q1": float(q1), "q3": float(q3),
        "whisker_lo": whisker_lo, "whisker_hi": whisker_hi,
        "outliers": [float(v) for v in outliers],
    }


def panel_costs_by_level(
    models: Models, present_panels: list[ProviderPanel], levels: dict[str, int], reference_words: int
) -> dict[str, dict[int, list[float]]]:
    """Real per-language dollar cost per provider panel and resource level."""
    panel_by_level = {}
    for panel in present_panels:
        m = models[panel["key"]]
        tp = m["token_parity"]
        eng_tokens = m["fertility"]["eng_Latn"] * reference_words
        by_level = defaultdict(list)
        for lang, lvl in levels.items():
            v = tp.get(lang)
            if v is not None:
                cost = v * eng_tokens * panel["input"] / 1_000_000
                by_level[lvl].append(cost)
        panel_by_level[panel["key"]] = dict(by_level)
    return panel_by_level


def log_ymin_ymax(values: list[float], default: tuple[float, float] = (0.1, 100)) -> tuple[float, float]:
    """Power-of-10 range covering `values`, guaranteed to have ymin < ymax."""
    if not values:
        return default
    ymin = 10 ** math.floor(math.log10(min(values)))
    ymax = 10 ** math.ceil(math.log10(max(values)))
    if ymin == ymax:
        ymax = ymin * 10
    return ymin, ymax


def log_ytick_opts(ymin: float, ymax: float) -> list[str]:
    ytick = [10 ** e for e in range(int(math.log10(ymin)), int(math.log10(ymax)) + 1)]
    return [
        r"    log ticks with fixed point,",
        r"    ytick={%s}," % ",".join(str(t) for t in ytick),
    ]


def assert_well_formed(tex: str, name: str, expected_tikzpictures: int = 1) -> None:
    assert tex.count(r"\begin{document}") == tex.count(r"\end{document}") == 1, f"{name}: unbalanced document"
    assert tex.count(r"\begin{tikzpicture}") == tex.count(r"\end{tikzpicture}") == expected_tikzpictures, (
        f"{name}: expected {expected_tikzpictures} tikzpicture(s)"
    )
    if r"\begin{axis}" in tex:
        assert tex.count(r"\begin{axis}") == tex.count(r"\end{axis}"), f"{name}: unbalanced axis"
    if r"\begin{minipage}" in tex:
        assert tex.count(r"\begin{minipage}") == tex.count(r"\end{minipage}"), f"{name}: unbalanced minipage"
    assert tex.count("{") == tex.count("}"), f"{name}: unbalanced braces"
