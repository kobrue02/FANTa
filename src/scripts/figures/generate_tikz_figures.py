"""Generate thesis TikZ/pgfplots figures and summary tables from an evaluate.py JSON file."""

import argparse
import csv
import functools
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

import langcodes

from common.utils import config_file
from common.data.languages import lang2tax
from scripts.figures.common import tikz
from scripts.figures.common.tikz import Families, Models, ProviderPanel, Rows

# ColorBrewer YlOrRd-9, pure-python interpolation.
_COST_STOPS = [
    (0.000, (0xff, 0xff, 0xcc)),
    (0.125, (0xff, 0xed, 0xa0)),
    (0.250, (0xfe, 0xd9, 0x76)),
    (0.375, (0xfe, 0xb2, 0x4c)),
    (0.500, (0xfd, 0x8d, 0x3c)),
    (0.625, (0xfc, 0x4e, 0x2a)),
    (0.750, (0xe3, 0x1a, 0x1c)),
    (0.875, (0xbd, 0x00, 0x26)),
    (1.000, (0x80, 0x00, 0x26)),
]

_FAMILY_COLORS = {
    "OpenAI/tiktoken": "openaiCol",
    "Chinese labs": "chinaCol",
    "Meta/Llama": "metaCol",
    "Encoder-only": "encCol",
    "Anthropic": "anthropicCol",
    "This work": "oursCol",
    "Reproduced baselines": "reproCol",
    "Other": "otherCol",
    # Leaderboard-only override.
    "Other approaches": "otherCol",
}
PRETTY = {"fanta": "FANTa", "bpe": "BPE", "superbpe": "SuperBPE", "parity_bpe": "Parity-BPE", "parity_bpe_skip": "Parity-BPE-ext",
          "word_splitter": "Word splitter", "char_splitter": "Character splitter"}
_STYLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "latex", "house_style.sty")


def _palette() -> dict[str, tuple[int, int, int]]:
    """RGB entries of the palette, read from latex/house_style.sty; only needed for standalone previews."""
    with open(_STYLE_FILE, encoding="utf-8") as f:
        text = f.read()
    return {m.group(1): tuple(int(x) for x in m.group(2).split(",")) for m in re.finditer(r"\\providecolor\{(\w+)\}\{RGB\}\{([\d, ]+)\}", text)}


PALETTE = _palette()
_FAMILY_RGB = {fam: PALETTE[col] for fam, col in _FAMILY_COLORS.items()}
# one house-style series per individually drawn tokenizer
_SERIES_STYLE = {"fanta": "hs ours", "bpe": "hs bpe", "superbpe": "hs superbpe", "parity_bpe": "hs parity",
                 "parity_bpe_skip": "hs parity, dashed",  # the 128k extension: official variant colour, dashed
                 "word_splitter": "hs ref, dashed", "char_splitter": "hs ref, densely dotted"}  # rule-based baselines: thin gray lines
_INDIVIDUAL_FAMILIES = ("This work", "Reproduced baselines")
# exact system_label strings of the 6 trained tokenizers (no prefix matching)
_REPO_TOKENIZER_NAMES = {"manta", "fanta", "superbpe", "bpe", "parity_bpe", "parity_bpe_skip", "word_splitter", "char_splitter"}
_OUR_CONTRIBUTION_NAMES = {"fanta"}
_REPRODUCED_BASELINE_NAMES = _REPO_TOKENIZER_NAMES - _OUR_CONTRIBUTION_NAMES
# the five baselines of the original comparison
_CORE_BASELINE_NAMES = {"manta", "superbpe", "bpe", "parity_bpe"}
MIN_ROWS_FOR_TWO_COLUMN_LEADERBOARD = 12
_ENCODER_ONLY_NAMES = {"bert-base-multilingual-cased", "xlm-roberta-base"}

# Joshi et al. 2020's 6-class names.
_RESOURCE_LEVEL_LABELS = {
    0: "0: Left-Behinds",
    1: "1: Scraping-Bys",
    2: "2: Hopefuls",
    3: "3: Rising Stars",
    4: "4: Underdogs",
    5: "5: Winners",
}

# Published input pricing ($/M tokens), live-fetched.
_PROVIDER_PANELS: list[ProviderPanel] = [
    {"key": "deepseek-ai/DeepSeek-V4-Pro", "display": "DeepSeek V4-Pro", "input": 0.435, "color": (214, 96, 42)},
    {"key": "tiktoken:o200k_base", "display": "GPT-4o", "input": 2.50, "color": (16, 110, 118)},
    {"key": "claude-opus-5", "display": "Claude Opus 5", "input": 5.00, "color": (180, 60, 60)},  # anthropicCol
    {"key": "moonshotai/Kimi-K3", "display": "Kimi K3", "input": 3.00, "color": (60, 150, 130)},
]


def family_of(name: str) -> str:
    if name in _OUR_CONTRIBUTION_NAMES:
        return "This work"
    if name in _REPRODUCED_BASELINE_NAMES:
        return "Reproduced baselines"
    lname = name.lower()
    if name.startswith("tiktoken:") or name.startswith("openai"):
        return "OpenAI/tiktoken"
    if "claude" in lname or name.startswith("anthropic"):
        return "Anthropic"
    if name.startswith("Qwen") or name.startswith("deepseek") or name.startswith("moonshotai"):
        return "Chinese labs"
    if name.startswith("meta-llama") or name == "NousResearch/Llama-2-7b-hf":
        return "Meta/Llama"
    if name in _ENCODER_ONLY_NAMES:
        return "Encoder-only"
    return "Other"


def short_name(name: str) -> str:
    return name.split("/")[-1].replace("tiktoken:", "tk:")


def esc(s: str) -> str:
    """LaTeX-escape a literal label."""
    return s.replace("_", r"\_")


def fam_key(fam: str) -> str:
    """Filesystem- and macro-safe family name for .dat filenames."""
    return fam.replace("/", "_").replace(" ", "_")


@functools.lru_cache(maxsize=None)
def lang_display_name(code: str) -> str:
    """Language name via langcodes ('shn_Mymr' -> 'Shan'), falling back to the raw code."""
    try:
        if "_" in code:
            lang, script = code.split("_", 1)
            name = langcodes.Language.get(f"{lang}-{script}").language_name()
        else:
            name = langcodes.Language.get(code).language_name()
        return name.replace(" (individual language)", "")
    except Exception:  # noqa: BLE001  langcodes raises various errors on a malformed code
        return code


def load_rows(results_path: str, exclude: Iterable[str] | None = None) -> tuple[Rows, Models]:
    """Return (rows, models).

    Args:
        exclude: Tokenizer names to drop.
    """
    exclude = set(exclude) if exclude else set()
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    models = {
        k: v for k, v in data.items()
        if not k.startswith("_") and isinstance(v, dict) and k not in exclude
    }
    missing_spread = [k for k, m in models.items() if "token_parity_spread" not in m]
    if missing_spread:
        plural = len(missing_spread) != 1
        raise ValueError(
            f"{len(missing_spread)} entr{'ies' if plural else 'y'} in {results_path!r} "
            f"{'have' if plural else 'has'} no token_parity_spread; "
            f"run scripts/analysis/backfill_anchor_invariant_parity.py on it first: {missing_spread}"
        )

    rows = []
    for name, m in models.items():
        rows.append({
            "name": name,
            "short": short_name(name),
            "family": family_of(name),
            "avg_compression": m["avg_compression"],
            "gini": m["gini"],
            "spread": m["token_parity_spread"],
            "token_parity": m["token_parity"],
        })
    rows.sort(key=lambda r: r["spread"])
    for i, r in enumerate(rows):
        r["idx"] = i
    return rows, models


def load_failed(results_path: str) -> dict[str, str]:
    """Return {repo_id: error_message} of failed repos, which load_rows() discards."""
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("_failed", {})


def compute_families(rows: Rows) -> Families:
    return [f for f in _FAMILY_COLORS if any(r["family"] == f for r in rows)]


def write_bar_data(rows: Rows, families: Families, out_dir: str) -> None:
    for fam in families:
        with open(os.path.join(out_dir, f"bar_{fam_key(fam)}.dat"), "w", encoding="utf-8") as f:
            f.write("idx spread\n")
            for r in rows:
                if r["family"] == fam:
                    f.write(f"{r['idx']} {r['spread']:.4f}\n")


def write_scatter_data(rows: Rows, families: Families, out_dir: str) -> None:
    for fam in families:
        with open(os.path.join(out_dir, f"scatter_{fam_key(fam)}.dat"), "w", encoding="utf-8") as f:
            f.write("avg_compression spread\n")
            for r in rows:
                if r["family"] == fam:
                    f.write(f"{r['avg_compression']:.4f} {r['spread']:.4f}\n")


def gen_spread_leaderboard_tex(
    rows: Rows, families: Families, out_dir: str, data_prefix: str = "",
    xlabel: str = "Token-parity spread (max/min across all languages, anchor-invariant)",
    fig_name: str = "spread_leaderboard",
    row_height_cm: float = 0.7,
    min_rows_for_two_columns: int = MIN_ROWS_FOR_TWO_COLUMN_LEADERBOARD,
) -> str:
    """Spread leaderboard, in two side-by-side panels above min_rows_for_two_columns."""
    n = len(rows)
    single_column = n < min_rows_for_two_columns
    if single_column:
        columns = [rows]
    else:
        half = math.ceil(n / 2)
        columns = [rows[:half], rows[half:]]
    col_height = max(8.0, len(columns[0]) * row_height_cm) if columns else 8.0

    preamble = [r"\documentclass{standalone}", r"\usepackage{pgfplots}", r"\pgfplotsset{compat=1.18}"]
    for fam in families:
        r_, g_, b_ = _FAMILY_RGB[fam]
        preamble.append(r"\definecolor{%s}{RGB}{%d,%d,%d}" % (_FAMILY_COLORS[fam], r_, g_, b_))

    if single_column:
        # One shared x-axis in the single-column case avoids the two-column auto-scale mismatch.
        col_rows = columns[0]
        idx_min = min(r["idx"] for r in col_rows)
        idx_max = max(r["idx"] for r in col_rows)
        yticklabels = ", ".join(f"{{{esc(r['short'])}}}" for r in col_rows)
        body = [
            r"\begingroup\centering",
            r"\begin{tikzpicture}",
            r"\begin{axis}[",
            r"    xbar,",
            r"    scale only axis,",
            r"    width=0.85\linewidth, height=%.1fcm," % col_height,
            r"    x tick label style={font=\tiny},",
            r"    xmin=0,",
            r"    ytick={%s}," % ",".join(str(r["idx"]) for r in col_rows),
            r"    yticklabels={%s}," % yticklabels,
            r"    yticklabel style={font=\scriptsize},",
            r"    y dir=reverse,",
            r"    ymin=%g, ymax=%g," % (idx_min - 0.7, idx_max + 0.3),
            r"    bar width=8pt,",
            r"    axis y line*=left, axis x line*=bottom,",
            r"]",
        ]
        for fam in families:
            col = _FAMILY_COLORS[fam]
            body.append(
                r"\addplot+[xbar, fill=%s, draw=%s, bar shift=0pt] table [x=spread, y=idx] {%sbar_%s.dat};"
                % (col, col, data_prefix, fam_key(fam))
            )
        body += [r"\end{axis}", r"\end{tikzpicture}"]
        body.append(r"\par\vspace{0.1cm}\scriptsize %s\par" % esc(xlabel))
        body.append(r"\vspace{0.2cm}\scriptsize")
        for fam in families:
            col = _FAMILY_COLORS[fam]
            body.append(r"\tikz{\fill[%s] (0,0) rectangle (0.9em,0.6em);}~%s\quad" % (col, esc(fam)))
        body.append(r"\par\endgroup")
        full_tex, _ = tikz.write_standalone_and_body(fig_name, preamble, body, out_dir)
        return full_tex

    # Outer \begingroup\centering, not just the per-panel \centering below.
    body = [r"\begingroup\centering"]
    for ci, col_rows in enumerate(columns):
        if not col_rows:
            continue
        is_last = ci == len(columns) - 1
        idx_min = min(r["idx"] for r in col_rows)
        idx_max = max(r["idx"] for r in col_rows)
        yticklabels = ", ".join(f"{{{esc(r['short'])}}}" for r in col_rows)
        body.append(r"\begin{minipage}[t]{0.47\linewidth}")
        if is_last:
            # Right panel's own yticklabels overhang into the left panel
            body.append(r"\hspace{2.6cm}")
            axis_width = r"\linewidth-2.9cm"
        else:
            body.append(r"\centering")
            axis_width = r"0.9\linewidth"
        body += [
            r"\begin{tikzpicture}",
            r"\begin{axis}[",
            r"    xbar,",
            r"    scale only axis,",
            r"    width=%s, height=%.1fcm," % (axis_width, col_height),
            # No per-panel xlabel (one shared label follows both minipages); \tiny ticks for extra clip margin.
            r"    x tick label style={font=\tiny},",
            r"    xmin=0,",
            r"    ytick={%s}," % ",".join(str(r["idx"]) for r in col_rows),
            r"    yticklabels={%s}," % yticklabels,
            r"    yticklabel style={font=\scriptsize},",
            r"    y dir=reverse,",
            r"    ymin=%g, ymax=%g," % (idx_min - 0.7, idx_max + 0.3),
            r"    bar width=5pt,",
            r"    axis y line*=left, axis x line*=bottom,",
            r"]",
        ]
        for fam in families:
            col = _FAMILY_COLORS[fam]
            body.append(
                r"\addplot+[xbar, fill=%s, draw=%s, bar shift=0pt] table [x=spread, y=idx] {%sbar_%s.dat};"
                % (col, col, data_prefix, fam_key(fam))
            )
        body += [r"\end{axis}", r"\end{tikzpicture}", r"\end{minipage}"]
        if not is_last:
            # Fixed, linewidth-relative gap, not \hfill.
            body.append(r"\hspace{0.02\linewidth}")

    # One shared x-axis label, not one per panel.
    body.append(r"\par\vspace{0.1cm}\scriptsize %s\par" % esc(xlabel))

    # Manual legend, not a pgfplots one.
    body.append(r"\vspace{0.2cm}\scriptsize")
    for fam in families:
        col = _FAMILY_COLORS[fam]
        body.append(r"\tikz{\fill[%s] (0,0) rectangle (0.9em,0.6em);}~%s\quad" % (col, esc(fam)))
    body.append(r"\par\endgroup")
    full_tex, _ = tikz.write_standalone_and_body(fig_name, preamble, body, out_dir)
    return full_tex


def _label_anchor_offsets(
    labeled_points: Rows, all_x_values: list[float], pad: float = 0.06
) -> list[tuple[str, float, float]]:
    """Pick a TikZ anchor and (dx, dy) nudge per labeled point, away from plot edges and each other."""
    xmin, xmax = min(all_x_values), max(all_x_values)
    xmid = (xmin + xmax) / 2
    by_y = sorted(range(len(labeled_points)), key=lambda i: labeled_points[i]["spread"])
    vertical = {}
    for rank, i in enumerate(by_y):
        vertical[i] = "south" if rank % 2 == 0 else "north"

    out = []
    for i, r in enumerate(labeled_points):
        horiz = "west" if r["avg_compression"] < xmid else "east"
        vert = vertical[i]
        dx = pad if horiz == "west" else -pad
        dy = pad if vert == "south" else -pad
        out.append((f"{vert} {horiz}", dx, dy))
    return out


def gen_landscape_tex(rows: Rows, families: Families, out_dir: str, data_prefix: str = "") -> str:
    best_spread = min(rows, key=lambda r: r["spread"])
    worst_spread = max(rows, key=lambda r: r["spread"])
    best_compression = max(rows, key=lambda r: r["avg_compression"])
    # Dedup by name: a tokenizer can win several superlatives and must be labeled once.
    seen_names = set()
    labeled = []
    for r in (best_spread, worst_spread, best_compression):
        if r["name"] not in seen_names:
            seen_names.add(r["name"])
            labeled.append(r)
    anchors = _label_anchor_offsets(labeled, [r["avg_compression"] for r in rows])

    preamble = [r"\documentclass{standalone}", r"\usepackage{pgfplots}", r"\pgfplotsset{compat=1.18}"]
    for fam in families:
        r_, g_, b_ = _FAMILY_RGB[fam]
        preamble.append(r"\definecolor{%s}{RGB}{%d,%d,%d}" % (_FAMILY_COLORS[fam], r_, g_, b_))
    body = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    width=12cm, height=9cm,",
        r"    xlabel={Average byte-per-token compression (higher = more compact)},",
        r"    ylabel={Token-parity spread (anchor-invariant; lower = more equitable)},",
        r"    legend style={at={(1.02,1)}, anchor=north west, font=\scriptsize, draw=none},",
        r"    grid=both, grid style={gray!15},",
        r"    axis lines=left,",
        r"    enlarge x limits={abs=0.15}, enlarge y limits={abs=0.6},",
        r"]",
    ]
    for fam in families:
        col = _FAMILY_COLORS[fam]
        body.append(
            r"\addplot+[only marks, mark=*, mark size=2pt, color=%s] table [x=avg_compression, y=spread] {%sscatter_%s.dat};"
            % (col, data_prefix, fam_key(fam))
        )
        body.append(r"\addlegendentry{%s}" % fam)
    for r, (anchor, dx, dy) in zip(labeled, anchors):
        body.append(
            r"\node[font=\scriptsize, anchor=%s] at (axis cs:%.3f,%.3f) {%s};"
            % (anchor, r["avg_compression"] + dx, r["spread"] + dy, esc(r["short"]))
        )
    body += [r"\end{axis}", r"\end{tikzpicture}"]
    full_tex, _ = tikz.write_standalone_and_body("landscape", preamble, body, out_dir)
    return full_tex


def _grouped_positions(
    rows: Rows, families: Families, gap: float = 0.7
) -> tuple[Rows, dict[str, float], list[tuple[str, float, float]], float]:
    """Return (ordered_rows, {model_name: position}, [(family, start, end)], total_extent), grouped by family and sorted by spread."""
    ordered = []
    positions = {}
    blocks = []
    x = 0.0
    for fam in families:
        fam_rows = sorted((r for r in rows if r["family"] == fam), key=lambda r: r["spread"])
        if not fam_rows:
            continue
        x_start = x
        for r in fam_rows:
            positions[r["name"]] = x
            ordered.append(r)
            x += 1.0
        blocks.append((fam, x_start, x))
        x += gap
    total = x - gap if blocks else 0.0
    return ordered, positions, blocks, total


def _estimate_label_width_cm(s: str, pt_per_char: float = 3.6) -> float:
    r"""Generous estimate of a \tiny label's width, so the family bar does not paint over long names."""
    pt_to_cm = 0.03514
    return len(s) * pt_per_char * pt_to_cm


def _separate_labels(centers: list[float], half_extents: list[float], min_gap: float = 0.3) -> list[float]:
    """Move 1-D label centres apart until neighbours are at least `min_gap` apart, keeping their order."""
    order = sorted(range(len(centers)), key=lambda i: centers[i])
    out = list(centers)
    for _ in range(50):
        moved = False
        for lo, hi in zip(order, order[1:]):
            overlap = half_extents[lo] + half_extents[hi] + min_gap - (out[hi] - out[lo])
            if overlap > 1e-9:
                out[lo] -= overlap / 2
                out[hi] += overlap / 2
                moved = True
        if not moved:
            break
    return out


def gen_heatmap_tex(
    rows: Rows, models: Models, families: Families, out_dir: str,
    n_langs: int = 20, n_buckets: int = 40, cell_cm: float = 0.42, gap: float = 0.7,
    max_grid_height_cm: float = 19.0,
) -> tuple[str, list[str]]:
    """Heatmap with models as rows and languages as columns (worst first), to fit a portrait page."""
    worst_by_lang: dict[str, float] = {}
    for m in models.values():
        for lang, v in m["token_parity"].items():
            worst_by_lang[lang] = max(worst_by_lang.get(lang, 0), v)
    top_langs = sorted(worst_by_lang, key=lambda l: -worst_by_lang[l])[:n_langs]
    n_cols = len(top_langs)

    ordered, row_pos, blocks, total_height = _grouped_positions(rows, families, gap=gap)
    if total_height > 0:
        cell_cm = min(cell_cm, max_grid_height_cm / total_height)
    # .get(l), not [l]: an in-progress eval may lack some keys.
    all_vals = [
        v for r in ordered for l in top_langs
        for v in [models[r["name"]]["token_parity"].get(l)] if v is not None
    ]
    vmax = max(all_vals)

    def bucket_of(v: float) -> int:
        t = math.sqrt(max(0.0, v - 1)) / math.sqrt(max(vmax - 1, 1e-9))
        return min(n_buckets - 1, int(t * n_buckets))

    def y_of(pos: float) -> float:
        """Convert a rank from the top into TikZ's bottom-up y."""
        return total_height - pos - 1

    # the ramp heat0..heat39 and the family colours are defined in latex/house_style.sty
    assert n_buckets == 40, "the house-style ramp has 40 steps"
    preamble = [r"\documentclass{standalone}", r"\usepackage{house_style}"]
    body = [r"\begin{tikzpicture}[x=%.2fcm, y=%.2fcm]" % (cell_cm, cell_cm)]

    # No data for a model/language stays blank.
    for r in ordered:
        y = y_of(row_pos[r["name"]])
        for xi, lang in enumerate(top_langs):
            v = models[r["name"]]["token_parity"].get(lang)
            if v is None:
                continue
            b = bucket_of(v)
            body.append(r"\fill[heat%d] (%d,%.2f) rectangle ++(1,1);" % (b, xi, y))

    # Gridlines drawn per block so the family gap stays a visible break.
    for _, y0, y1 in blocks:
        body.append(r"\draw[white, line width=0.3pt] (0,%.2f) grid (%d,%.2f);" % (y_of(y1) + 1, n_cols, y_of(y0) + 1))

    # Family header drawn before row labels, so labels win if the width estimate runs short.
    row_label_margin = max((_estimate_label_width_cm(r["short"]) for r in ordered), default=1.0) / cell_cm
    header_x1 = -(0.3 + row_label_margin + 0.5)
    header_x0 = header_x1 - 0.4
    # Rotated family labels are longer than one- or two-row blocks, so spread them.
    label_y = _separate_labels(
        [(y_of(y1) + 1 + y_of(y0) + 1) / 2 for _, y0, y1 in blocks],
        [_estimate_label_width_cm(fam, pt_per_char=3.3) / cell_cm / 2 for fam, _, _ in blocks],
    )
    for (fam, y0, y1), ly in zip(blocks, label_y):
        col = _FAMILY_COLORS.get(fam, "otherCol")
        body.append(
            r"\fill[%s] (%.2f,%.2f) rectangle (%.2f,%.2f);" % (col, header_x0, y_of(y1) + 1, header_x1, y_of(y0) + 1)
        )
        body.append(r"\node[anchor=south, rotate=90, font=\tiny\bfseries] at (%.2f,%.2f) {%s};" % (header_x0 - 0.1, ly, esc(fam)))

    # Row labels drawn after the family bar so text stays on top.
    for r in ordered:
        y = y_of(row_pos[r["name"]])
        body.append(r"\node[anchor=east, font=\tiny] at (-0.2,%.2f) {%s};" % (y + 0.5, esc(r["short"])))

    # Column labels: language name plus code in small gray, rotated, above the grid.
    for xi, lang in enumerate(top_langs):
        body.append(
            r"\node[anchor=south west, rotate=45, font=\tiny] at (%d,%.2f) {%s \textcolor{gray}{\texttt{\tiny(%s)}}};"
            % (xi, total_height + 0.15, esc(lang_display_name(lang)), esc(lang))
        )

    # Legend to the right of the grid, full height.
    legend_x0 = n_cols + 0.8
    legend_steps = 20
    for i in range(legend_steps):
        frac = i / (legend_steps - 1)
        b = min(n_buckets - 1, int(frac * n_buckets))
        y0 = total_height * i / legend_steps
        y1 = total_height * (i + 1) / legend_steps
        body.append(r"\fill[heat%d] (%.2f,%.3f) rectangle (%.2f,%.3f);" % (b, legend_x0, y0, legend_x0 + 0.8, y1))
    body.append(r"\draw (%.2f,0) rectangle (%.2f,%.2f);" % (legend_x0, legend_x0 + 0.8, total_height))
    body.append(r"\node[anchor=west, font=\tiny] at (%.2f,0) {1.0$\times$ (parity)};" % (legend_x0 + 0.9))
    body.append(r"\node[anchor=west, font=\tiny] at (%.2f,%.2f) {%.1f$\times$};" % (legend_x0 + 0.9, total_height, vmax))
    body.append(
        r"\node[anchor=west, font=\tiny, align=left, text width=2.2cm] at (%.2f,%.2f) {color scale: "
        r"$\sqrt{v-1}$ (dark = parity, yellow = worst)};" % (legend_x0 + 0.9, total_height * 0.5)
    )
    body.append(r"\end{tikzpicture}")
    full_tex, _ = tikz.write_standalone_and_body("heatmap", preamble, body, out_dir)
    return full_tex, top_langs


def load_indigenous_panel_rows(results_path: str, exclude: Iterable[str] | None = None) -> tuple[Rows, Models]:
    """Load an indigenous_panel JSON into load_rows' row shape and return (rows, models)."""
    exclude = set(exclude) if exclude else set()
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    models = {
        k: v for k, v in data.items()
        if not k.startswith("_") and isinstance(v, dict) and k not in exclude
    }
    missing = [k for k, m in models.items() if "morphology_spread" not in m]
    if missing:
        plural = len(missing) != 1
        raise ValueError(
            f"{len(missing)} entr{'ies' if plural else 'y'} in {results_path!r} "
            f"{'have' if plural else 'has'} no morphology_spread; expected "
            f"--eval-data-source indigenous_panel results (see "
            f"common.eval.cross_tokenizer.evaluate_on_indigenous_panel): {missing}"
        )

    rows = []
    for name, m in models.items():
        rows.append({
            "name": name,
            "short": short_name(name),
            "family": family_of(name),
            "avg_compression": m["combined"]["avg_compression"],
            "gini": m["combined"].get("gini"),  # only present in legacy result files (a mixed-anchor Gini is not meaningful)
            "spread": m["morphology_spread"]["fertility_spread"],
        })
    rows.sort(key=lambda r: r["spread"])
    for i, r in enumerate(rows):
        r["idx"] = i
    return rows, models


def gen_indigenous_panel_parity_bars_tex(
    rows: Rows, models: Models, families: Families, langs: list[str], anchor: str, fig_name: str,
    out_dir: str, data_prefix: str = "", ymode: str = "linear", labels: dict[str, str] | None = None,
) -> str:
    """Grouped bar chart for one anchor group: languages on x, one bar per tokenizer family mean."""
    family_models = defaultdict(list)
    for r in rows:
        family_models[r["family"]].append(r["name"])

    def family_mean(fam: str, lang: str) -> float | None:
        vals: list[float] = []
        for name in family_models[fam]:
            v = models[name]["token_parity_by_anchor"].get(anchor, {}).get("token_parity", {}).get(lang)
            if v is not None:
                vals.append(v)
        return sum(vals) / len(vals) if vals else None

    preamble = [r"\documentclass{standalone}", r"\usepackage{house_style}"]  # palette and axis style live in the style file

    # Excluded rather than empty-barred: an empty addplot shifts later legend numbering.
    present_families = [fam for fam in families if any(family_mean(fam, lang) is not None for lang in langs)]
    dropped_families = [fam for fam in families if fam not in present_families]
    if dropped_families:
        print(
            f"  {fig_name}: {len(dropped_families)} family/families with NO data for this anchor group, "
            f"omitted from the legend to avoid a pgfplots empty-plot misalignment: {dropped_families}"
        )

    for fam in present_families:
        path = os.path.join(out_dir, f"bar_{fig_name}_{fam_key(fam)}.dat")
        with open(path, "w", encoding="utf-8") as f:
            f.write("lang parity\n")
            for lang in langs:
                v = family_mean(fam, lang)
                if v is None:
                    continue
                f.write(f"{lang} {v:.4f}\n")

    symbolic_coords = ",".join(langs)
    xticklabels = ", ".join(f"{{{esc((labels or {}).get(lang) or lang_display_name(lang))}}}" for lang in langs)

    raw_vals = [family_mean(fam, lang) for fam in present_families for lang in langs]
    all_vals: list[float] = [v for v in raw_vals if v is not None]

    if not all_vals:
        # Nothing to derive a bound from, so use the plain linear axis.
        y_axis_lines = [r"    ymin=0,"]
    else:
        data_min, data_max = min(all_vals), max(all_vals)
        y_axis_lines = _indigenous_panel_y_axis_lines(ymode, data_min, data_max)

    # One layout for every panel (house style); language labels rotate only when there are many.
    rotate = len(langs) > INDIGENOUS_PARITY_ROTATE_LABELS_ABOVE
    group_pt = min(70.0, INDIGENOUS_PARITY_GROUP_SHARE * INDIGENOUS_PARITY_AXIS_PT / max(len(langs), 1))  # a bar group fills a fixed share of its language slot
    bar_width = (group_pt - INDIGENOUS_PARITY_WIDE_BAR_SEP_PT * (len(present_families) - 1)) / max(len(present_families), 1)
    body = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    ybar=%gpt, bar width=%.1fpt," % (INDIGENOUS_PARITY_WIDE_BAR_SEP_PT, bar_width),
        r"    symbolic x coords={%s}," % symbolic_coords,
        r"    xtick=data,",
        r"    xticklabels={%s}," % xticklabels,
        (r"    x tick label style={rotate=40, anchor=east}," if rotate else ""),
        r"    ylabel={mean token parity vs %s}," % esc(anchor),
        *y_axis_lines,
        r"    enlarge x limits=%.3f," % (0.5 / max(len(langs), 1)),
        r"    extra y ticks={1},",
        r"    extra y tick labels={},",
        r"    extra y tick style={grid=major, major grid style={dashed, colRef, line width=0.55pt}}, % style-ok: the dashed reference line at parity 1",
        r"]",
    ]
    body = [line for line in body if line]
    for fam in present_families:
        col_name = _FAMILY_COLORS[fam]
        body.append(r"\addplot+[solid, mark=none, fill=%s, draw=white, line width=0.3pt] table [x=lang, y=parity] {%sbar_%s_%s.dat};"
                    % (col_name, data_prefix, fig_name, fam_key(fam)))
        body.append(r"\addlegendentry{%s}" % esc(fam))
    body += [r"\end{axis}", r"\end{tikzpicture}"]

    full_tex, _ = tikz.write_standalone_and_body(fig_name, preamble, body, out_dir)
    return full_tex


INDIGENOUS_PARITY_HEIGHT_CM = 4.4  # axis height of the grouped parity bars
INDIGENOUS_PARITY_ROTATE_LABELS_ABOVE = 6  # rotate x tick labels only above this many languages
INDIGENOUS_PARITY_WIDE_HEIGHT_CM = 5.0  # axis height for many languages (11)
INDIGENOUS_PARITY_AXIS_PT = 370.0  # approximate plotting width of a full-width axis in pt
INDIGENOUS_PARITY_GROUP_SHARE = 0.6  # share of a language's slot that its bar group fills
INDIGENOUS_PARITY_WIDE_BAR_SEP_PT = 1.0  # separation of bars inside a group (pgfplots default is 2 pt)


def _indigenous_panel_y_axis_lines(ymode: str, data_min: float, data_max: float) -> list[str]:
    """The ymin/ymax/ticks block of the parity bar axis, shared with the empty-data fallback."""
    if ymode == "log":
        # Power-of-10 bounds, as in the api-cost log boxplots
        ymin_pow = math.floor(math.log10(data_min))
        ymax_pow = math.ceil(math.log10(data_max))
        ymin, ymax = 10 ** ymin_pow, 10 ** ymax_pow
        yticks = ",".join(str(10 ** p) for p in range(ymin_pow, ymax_pow + 1))
        y_axis_lines = [
            r"    ymode=log,",
            r"    ymin=%g, ymax=%g," % (ymin, ymax),
            r"    log ticks with fixed point,",
            r"    ytick={%s}," % yticks,
        ]
    else:
        # Zoomed to the data: readings are relative to the parity=1 line, not 0.
        ymin = math.floor(data_min * 10) / 10
        y_axis_lines = [r"    ymin=%.2f," % ymin]
    return y_axis_lines


SCRIPT_CONTRAST = {"anchor": "en", "latin": "crk", "syllabics": "crk_Cans"}  # Plains Cree in Latin (panel) next to syllabics (BOUQuET)


def generate_indigenous_panel_figures(
    results_path: str, out_dir: str, data_prefix: str | None = None, exclude: Iterable[str] | None = None,
    extra_results_path: str | None = None,
) -> tuple[Rows, Families, dict[str, list[str]]]:
    """Indigenous-panel counterpart of generate().

    Args:
        exclude: See load_indigenous_panel_rows.
        extra_results_path: BOUQuET results JSON whose syllabic Plains Cree (crk_Cans) joins the English-anchored figure.
    """
    from common.data.indigenous import panel as indigenous_panel

    os.makedirs(out_dir, exist_ok=True)
    base_prefix = out_dir.replace(os.sep, "/") if data_prefix is None else data_prefix
    if base_prefix and not base_prefix.endswith("/"):
        base_prefix += "/"

    rows, models = load_indigenous_panel_rows(results_path, exclude=exclude)
    families = compute_families(rows)

    langs_by_anchor = defaultdict(list)
    for meta in indigenous_panel.PAIRS.values():
        langs_by_anchor[meta["anchor"]].append(meta["code"])
    labels: dict[str, str] = {}
    if extra_results_path:
        with open(extra_results_path, encoding="utf-8") as f:
            extra = json.load(f)
        anchor, syl = SCRIPT_CONTRAST["anchor"], SCRIPT_CONTRAST["syllabics"]
        for name, m in models.items():
            value = extra.get(name, {}).get("token_parity", {}).get(syl)
            if value is not None:
                m["token_parity_by_anchor"].setdefault(anchor, {}).setdefault("token_parity", {})[syl] = value
        langs_by_anchor[anchor].append(syl)
        labels = {SCRIPT_CONTRAST["latin"]: "Plains Cree (Latin)", syl: "Plains Cree (syllabics)"}
    for anchor in langs_by_anchor:
        langs_by_anchor[anchor].sort()

    written = {}
    for anchor, langs in sorted(langs_by_anchor.items()):
        anchor_dir = os.path.join(out_dir, f"parity_vs_{anchor}")
        # Clear outdated files from a prior run.
        if os.path.isdir(anchor_dir):
            for fname in os.listdir(anchor_dir):
                fpath = os.path.join(anchor_dir, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
        os.makedirs(anchor_dir, exist_ok=True)
        fig_name = f"indigenous_panel_parity_vs_{anchor}"

        # log vs. linear is decided from this anchor group's own data spread
        raw_vals = [
            models[name]["token_parity_by_anchor"].get(anchor, {}).get("token_parity", {}).get(lang)
            for name in models for lang in langs
        ]
        raw_vals = [v for v in raw_vals if v is not None]
        ymode = "log" if (raw_vals and max(raw_vals) / min(raw_vals) > 3) else "linear"

        tex = gen_indigenous_panel_parity_bars_tex(
            rows, models, families, langs, anchor, fig_name, anchor_dir,
            data_prefix=f"{base_prefix}parity_vs_{anchor}/", ymode=ymode, labels=labels if anchor == SCRIPT_CONTRAST["anchor"] else None,
        )
        tikz.assert_well_formed(tex, f"fig_{fig_name}.tex")
        written[anchor] = langs
        print(f"wrote parity_vs_{anchor}/ ({len(langs)} languages, {len(families)} tokenizer families)")

    print(f"{len(rows)} models, {len(families)} families")
    print("wrote one parity_vs_<anchor>/ subdirectory per anchor language under", out_dir)
    return rows, families, written


def gen_unk_share_tex(unk_share: dict[str, Any], models: Models, langs: list[str], out_dir: str, cell_cm: float = 0.42, n_buckets: int = 40) -> str:
    """Heatmap of the percent of text bytes under an [UNK] token per tokenizer and language, with a mean column."""
    names = [n for n in unk_share if not n.startswith("_") and n in models]

    def share(name: str, lang: str) -> float | None:
        v = unk_share[name].get(lang)
        return v["bytes_unk"] / v["bytes"] if v and v["bytes"] else None

    def macro(name: str) -> float:
        vals = [x for x in (share(name, l) for l in unk_share[name]) if x is not None]
        return sum(vals) / len(vals) if vals else 0.0

    names.sort(key=lambda n: -macro(n))
    n_cols = len(langs) + 1  # + the all-languages column
    assert n_buckets == 40, "the house-style ramp heat0..heat39 (latex/house_style.sty) has 40 steps"
    preamble = [r"\documentclass{standalone}", r"\usepackage{house_style}"]
    body = [r"\begin{tikzpicture}[x=%.2fcm, y=%.2fcm]" % (cell_cm, cell_cm)]

    def cell(x: float, y: float, v: float | None) -> None:
        if v is None:
            return
        b = min(n_buckets - 1, int(v * n_buckets))
        body.append(r"\fill[heat%d] (%.2f,%.2f) rectangle ++(1,1);" % (b, x, y))
        txt = "0" if v < 0.005 else f"{100 * v:.0f}"
        colour = "white!70" if v < 0.005 else ("white" if v < 0.45 else "black")  # the ramp runs from dark navy (0%) to yellow (100%)
        body.append(r"\node[font=\tiny, text=%s] at (%.2f,%.2f) {%s};" % (colour, x + 0.5, y + 0.5, txt))

    n_rows = len(names)
    for ri, name in enumerate(names):
        y = n_rows - 1 - ri
        for xi, lang in enumerate(langs):
            cell(xi, y, share(name, lang))
        cell(len(langs) + 0.6, y, macro(name))  # a small gap before the all-languages column
        body.append(r"\node[anchor=east, font=\scriptsize] at (-0.2,%.2f) {%s};" % (y + 0.5, esc(short_name(name))))
    body.append(r"\draw[white, line width=0.3pt] (0,0) grid (%d,%d);" % (len(langs), n_rows))
    for xi, lang in enumerate(langs):
        body.append(
            r"\node[anchor=south west, rotate=45, font=\tiny] at (%d,%.2f) {%s \textcolor{gray}{\texttt{\tiny(%s)}}};"
            % (xi, n_rows + 0.15, esc(lang_display_name(lang)), esc(lang))
        )
    body.append(r"\node[anchor=south west, rotate=45, font=\tiny\bfseries] at (%.2f,%.2f) {all languages (mean)};" % (len(langs) + 0.6, n_rows + 0.15))
    legend_y = -1.6
    for i in range(10):
        body.append(r"\fill[heat%d] (%.2f,%.2f) rectangle ++(1.2,0.6);" % (min(n_buckets - 1, i * n_buckets // 9), i * 1.2, legend_y))
    body.append(r"\draw (0,%.2f) rectangle (12,%.2f);" % (legend_y, legend_y + 0.6))
    body.append(r"\node[anchor=north, font=\tiny] at (0,%.2f) {0\%%};" % (legend_y - 0.1))
    body.append(r"\node[anchor=north, font=\tiny] at (12,%.2f) {100\%%};" % (legend_y - 0.1))
    body.append(r"\node[anchor=west, font=\tiny] at (12.4,%.2f) {share of text bytes under an unknown token};" % (legend_y + 0.3))
    body.append(r"\end{tikzpicture}")
    full_tex, _ = tikz.write_standalone_and_body("unk_share", preamble, body, out_dir)
    return full_tex


def gen_resource_level_tex(
    rows: Rows, models: Models, families: Families, out_dir: str, data_prefix: str = ""
) -> tuple[str, dict[int, int], list[str]]:
    """Mean token_parity per tokenizer by resource level; thesis tokenizers individually, other families as one mean line."""
    levels, unresolved, present_levels, counts, row_level_means = tikz.resource_levels_and_means(rows, models)

    individual_rows = [r for r in rows if r["family"] in _INDIVIDUAL_FAMILIES]
    other_families = [f for f in families if f not in _INDIVIDUAL_FAMILIES]

    for r in individual_rows:
        path = os.path.join(out_dir, f"resourcelevel_{r['idx']}.dat")
        with open(path, "w", encoding="utf-8") as f:
            f.write("level parity\n")
            for lvl in present_levels:
                v = row_level_means[r["idx"]].get(lvl)
                if v is not None:
                    f.write(f"{lvl} {v:.4f}\n")

    for fam in other_families:
        fam_rows = [r for r in rows if r["family"] == fam]
        path = os.path.join(out_dir, f"resourcelevel_family_{fam_key(fam)}.dat")
        with open(path, "w", encoding="utf-8") as f:
            f.write("level mean lo hi\n")
            for lvl in present_levels:
                vals = [
                    row_level_means[r["idx"]][lvl] for r in fam_rows if lvl in row_level_means[r["idx"]]
                ]
                if vals:
                    f.write(f"{lvl} {sum(vals) / len(vals):.4f} {min(vals):.4f} {max(vals):.4f}\n")

    preamble = [r"\documentclass{standalone}", r"\usepackage{house_style}"]  # palette and axis style live in the style file
    xticklabels = ", ".join(f"{{{_RESOURCE_LEVEL_LABELS.get(l, str(l))}}}" for l in present_levels)
    body = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    xlabel={Linguistic resource level (Joshi et al. 2020)},",
        r"    ylabel={Mean token parity vs English},",
        r"    xtick={%s}," % ",".join(str(l) for l in present_levels),
        r"    xticklabels={%s}," % xticklabels,
        r"]",
    ]
    for fam in other_families:
        col = _FAMILY_COLORS.get(fam, "otherCol")
        fname = f"{data_prefix}resourcelevel_family_{fam_key(fam)}.dat"
        body.append(r"\addplot+[solid, color=%s, line width=0.8pt, mark=none] table [x=level, y=mean] {%s};" % (col, fname))
        body.append(r"\addlegendentry{%s}" % fam)
    for r in sorted(individual_rows, key=lambda r: r["family"] != "Reproduced baselines"):  # FANTA last, drawn on top
        style = _SERIES_STYLE.get(r["name"], "competitor")
        body.append(r"\addplot+[%s, mark=none] table [x=level, y=parity] {%sresourcelevel_%d.dat};" % (style, data_prefix, r["idx"]))  # plain lines, like the family lines and the token tax figure
        body.append(r"\addlegendentry{%s}" % esc(PRETTY.get(r["name"], r["short"])))
    body += [r"\end{axis}", r"\end{tikzpicture}"]
    full_tex, _ = tikz.write_standalone_and_body("resource_level", preamble, body, out_dir)
    return full_tex, dict(counts), unresolved


def gen_tokenizer_summary_table_tex(rows: Rows, models: Models, out_dir: str) -> str:
    """Full ranked tokenizer summary table with the exact values of the landscape scatter."""
    preamble = [r"\documentclass{standalone}", r"\usepackage{booktabs}"]
    body = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Tokenizer & Family & Compression & Fertility & Gini & Spread \\",
        r"\midrule",
    ]
    for r in rows:
        fertility_by_lang = models[r["name"]]["fertility"]  # per-language dict, like token_parity
        mean_fertility = sum(fertility_by_lang.values()) / len(fertility_by_lang)
        gini_str = f"{r['gini']:.3f}" if r["gini"] is not None else "--"
        body.append(
            r"%s & %s & %.2f & %.2f & %s & %.2f \\"
            % (esc(r["short"]), esc(r["family"]), r["avg_compression"], mean_fertility, gini_str, r["spread"])
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    full_tex, _ = tikz.write_standalone_and_body("tokenizer_summary_table", preamble, body, out_dir)
    return full_tex


def gen_resource_level_table_tex(rows: Rows, models: Models, out_dir: str) -> str:
    """Full tokenizer x resource-level mean token_parity table."""
    _levels, _unresolved, present_levels, _counts, row_level_means = tikz.resource_levels_and_means(rows, models)

    preamble = [r"\documentclass{standalone}", r"\usepackage{booktabs}"]
    col_spec = "ll" + "r" * len(present_levels)
    header = " & ".join(str(lvl) for lvl in present_levels)
    body = [
        r"\begin{tabular}{%s}" % col_spec,
        r"\toprule",
        r"Tokenizer & Family & %s \\" % header,
        r"\midrule",
    ]
    for r in rows:
        means = row_level_means[r["idx"]]
        cells = [f"{means[lvl]:.2f}" if lvl in means else "--" for lvl in present_levels]
        body.append(r"%s & %s & %s \\" % (esc(r["short"]), esc(r["family"]), " & ".join(cells)))
    body += [r"\bottomrule", r"\end{tabular}"]
    full_tex, _ = tikz.write_standalone_and_body("resource_level_table", preamble, body, out_dir)
    return full_tex


def gen_coverage_table_tex(rows: Rows, models: Models, failed: dict[str, str], out_dir: str) -> str:
    """Per-tokenizer language coverage and failed-repo table."""
    all_codes = set()
    for m in models.values():
        all_codes.update(m["token_parity"].keys())
    total = len(all_codes)

    preamble = [r"\documentclass{standalone}", r"\usepackage{booktabs}"]
    body = [
        r"\begin{tabular}{llr}",
        r"\toprule",
        r"Tokenizer & Family & Coverage \\",
        r"\midrule",
    ]
    for r in rows:
        n = len(models[r["name"]]["token_parity"])
        pct = 100.0 * n / total if total else 0.0
        body.append(r"%s & %s & %d/%d (%.0f\%%) \\" % (esc(r["short"]), esc(r["family"]), n, total, pct))
    for repo_id, error in sorted(failed.items()):
        msg = error if len(error) <= 60 else error[:57] + "..."  # table cell, not a log
        body.append(r"%s & %s & FAILED (%s) \\" % (esc(short_name(repo_id)), esc(family_of(repo_id)), esc(msg)))
    body += [r"\bottomrule", r"\end{tabular}"]
    full_tex, _ = tikz.write_standalone_and_body("coverage_table", preamble, body, out_dir)
    return full_tex


# Corpus facts not derivable from rows/models, computed once with pyarrow on the bouquet test split.
_BOUQUET_TEST_TOTAL_ROWS = 272_468
_BOUQUET_TEST_MEAN_ROWS_PER_LANG = 1_052


def gen_languages_corpus_table_tex(rows: Rows, models: Models, out_dir: str) -> str:
    """Small corpus-overview table: language count and skew toward low-resource and Latin script."""
    _levels, unresolved, _present_levels, level_counts, _row_level_means = tikz.resource_levels_and_means(rows, models)

    all_codes = set()
    for m in models.values():
        all_codes.update(m["token_parity"].keys())
    total_languages = len(all_codes)

    scripts = Counter(code.rsplit("_", 1)[-1] for code in all_codes)
    latin_count = scripts.get("Latn", 0)
    single_lang_scripts = sum(1 for c in scripts.values() if c == 1)

    preamble = [r"\documentclass{standalone}", r"\usepackage{booktabs}"]
    levels = []
    for lvl in range(6):
        label = " (least-resourced)" if lvl == 0 else " (most-resourced)" if lvl == 5 else ""
        levels.append((f"Level {lvl}{label}", str(level_counts.get(lvl, 0))))
    levels.append(("Not in Joshi et al. (2020)", str(len(unresolved))))
    overview = [
        ("Total languages", str(total_languages)),
        ("Distinct scripts", str(len(scripts))),
        ("Latin script", "%d (%.0f\\%%)" % (latin_count, 100 * latin_count / total_languages)),
        ("Scripts with 1 language", str(single_lang_scripts)),
        ("Test-split rows", f"{_BOUQUET_TEST_TOTAL_ROWS:,}".replace(",", "{,}")),
        ("Mean rows per language", f"{_BOUQUET_TEST_MEAN_ROWS_PER_LANG:,}".replace(",", "{,}")),
    ]
    overview += [("", "")] * (len(levels) - len(overview))
    body = [
        r"\small",
        r"\begin{tabular}{lrlr}",
        r"\toprule",
        r"\multicolumn{2}{c}{Resource level} & \multicolumn{2}{c}{Overview} \\",
        r"\cmidrule(r){1-2}\cmidrule(l){3-4}",
    ]
    for (lvl_label, lvl_n), (stat, value) in zip(levels, overview):
        body.append(f"{lvl_label} & {lvl_n} & {stat} & {value} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    full_tex, _ = tikz.write_standalone_and_body("languages_corpus_table", preamble, body, out_dir)
    return full_tex


def gen_api_cost_pricing_table_tex(models: Models, out_dir: str) -> str:
    """Per-token prices used by the API-cost boxplots, read from _PROVIDER_PANELS."""
    present_panels = [p for p in _PROVIDER_PANELS if p["key"] in models]
    preamble = [r"\documentclass{standalone}", r"\usepackage{booktabs}"]
    body = [
        r"\begin{tabular}{llr}",
        r"\toprule",
        r"Model & Family & Price (USD / 1M input tokens) \\",
        r"\midrule",
    ]
    for p in present_panels:
        body.append(
            r"%s & %s & %.3f \\" % (esc(p["display"]), esc(family_of(p["key"])), p["input"])
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    full_tex, _ = tikz.write_standalone_and_body("api_cost_pricing_table", preamble, body, out_dir)
    return full_tex


def write_full_csv(rows: Rows, models: Models, path: str) -> None:
    """Write the full per-(tokenizer, language) detail as CSV."""
    fieldnames = [
        "tokenizer", "family", "language",
        "token_parity", "token_parity_gm", "fertility", "per_lang_compression", "renyi",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            m = models[r["name"]]
            for lang in sorted(m["token_parity"]):
                writer.writerow({
                    "tokenizer": r["name"],
                    "family": r["family"],
                    "language": lang,
                    "token_parity": m["token_parity"].get(lang),
                    "token_parity_gm": m.get("token_parity_gm", {}).get(lang),
                    "fertility": m.get("fertility", {}).get(lang),
                    "per_lang_compression": m.get("per_lang_compression", {}).get(lang),
                    "renyi": m.get("renyi", {}).get(lang),
                })


def _panel_title(panel: ProviderPanel, models: Models) -> str:
    """Append '(N% complete)' when a panel's data is partial."""
    display = panel["display"]
    m = models.get(panel["key"], {})
    total = m.get("num_total_calls")
    if not total:
        return display
    completed = total - m.get("num_failed_calls", 0)
    pct = 100 * completed / total
    if pct < 99.5:
        return f"{display} ({pct:.0f}\\% complete)"
    return display


API_COST_PANEL_HEIGHT_CM = 3.4  # per-panel axis height of the 2x2 API-cost boxplots
API_COST_ROW_GAP_CM = 0.15  # vertical gap between the two panel rows


def gen_api_cost_boxplot_tex(models: Models, out_dir: str, reference_words: int = 1_000_000) -> tuple[str, list[str]]:
    """Per-resource-level cost boxplots, one auto-scaled subplot per provider."""
    present_panels = [p for p in _PROVIDER_PANELS if p["key"] in models]
    all_codes = set()
    for p in present_panels:
        all_codes.update(models[p["key"]]["token_parity"].keys())
    levels, unresolved = lang2tax.load_resource_levels(sorted(all_codes)) if all_codes else ({}, [])
    present_levels = sorted(set(levels.values())) if levels else list(range(6))

    # each panel uses the colour of the provider's family
    color_names = {p["key"]: _FAMILY_COLORS.get(family_of(p["key"]), "otherCol") for p in _PROVIDER_PANELS}
    preamble = [r"\documentclass{standalone}", r"\usepackage{house_style}"]

    panel_by_level = tikz.panel_costs_by_level(models, present_panels, levels, reference_words)

    body = []
    for i, panel in enumerate(_PROVIDER_PANELS):
        col = color_names[panel["key"]]
        # Only the bottom row (indices 2, 3) gets the x-axis label.
        xlabel_opt = [r"    xlabel={Linguistic resource level (Joshi et al. 2020)},"] if i >= 2 else []
        ylabel_opt = [r"    ylabel={Cost (USD)},"] if i % 2 == 0 else []  # one label per row: the right column shares the unit
        body.append(r"\begin{minipage}[t]{0.48\linewidth}")
        body.append(r"\centering")
        if panel["key"] not in models:
            # Placeholder range when there is no data.
            ymin, ymax = 0.1, 100.0
            ytick_opts = tikz.log_ytick_opts(ymin, ymax)
            body += [
                r"\begin{tikzpicture}",
                r"\begin{axis}[",
                r"    hs minipanel,",
                r"    ymode=log, ymin=%g, ymax=%g," % (ymin, ymax),
                r"    xmin=0.5, xmax=6.5,",
                r"    title={%s}," % _panel_title(panel, models),
                r"    xtick={1,2,3,4,5,6},",
                r"    xticklabels={0,1,2,3,4,5},",
                *xlabel_opt,
                *ylabel_opt,
                *ytick_opts,
                r"    boxplot/box extend=0.3,",
                r"]",
                r"\node[align=center, font=\footnotesize] at (axis cs:3.5,3.16) {Pending evaluation\\results};",
                r"\end{axis}",
                r"\end{tikzpicture}",
            ]
        else:
            by_level = panel_by_level[panel["key"]]
            ymin, ymax = tikz.log_ymin_ymax([c for vals in by_level.values() for c in vals])
            ytick_opts = tikz.log_ytick_opts(ymin, ymax)
            body += [
                r"\begin{tikzpicture}",
                r"\begin{axis}[",
                r"    boxplot/draw direction=y,",
                r"    hs minipanel,",
                r"    ymode=log, ymin=%g, ymax=%g," % (ymin, ymax),
                r"    title={%s}," % _panel_title(panel, models),
                r"    xtick={%s}," % ",".join(str(j + 1) for j in range(len(present_levels))),
                r"    xticklabels={%s}," % ",".join(str(l) for l in present_levels),
                *xlabel_opt,
                *ylabel_opt,
                *ytick_opts,
                r"    boxplot/box extend=0.3,",
                r"]",
            ]
            for lvl in present_levels:
                vals = by_level.get(lvl, [])
                if not vals:
                    continue
                stats = tikz.boxplot_stats(vals)
                outlier_coords = " ".join(f"(0,{v:.6f})" for v in stats["outliers"])
                body.append(
                    r"\addplot+[solid, boxplot prepared={median=%.6f,upper quartile=%.6f,lower quartile=%.6f,"
                    r"upper whisker=%.6f,lower whisker=%.6f},hs box=%s] coordinates {%s};"
                    % (
                        stats["median"], stats["q3"], stats["q1"], stats["whisker_hi"], stats["whisker_lo"],
                        col, outlier_coords,
                    )
                )
            body += [r"\end{axis}", r"\end{tikzpicture}"]
        body.append(r"\end{minipage}")
        body.append(r"\hfill" if i % 2 == 0 else r"\\[%.2fcm]" % API_COST_ROW_GAP_CM)

    full_tex = "\n".join(preamble + [r"\begin{document}"] + body + [r"\end{document}"])
    body_tex = "\n".join(body)
    with open(os.path.join(out_dir, "fig_api_cost_body.tex"), "w", encoding="utf-8") as f:
        f.write(body_tex)
    return full_tex, unresolved


def gen_api_cost_relative_boxplot_tex(
    models: Models, out_dir: str, reference_words: int = 1_000_000
) -> tuple[str, list[str]]:
    """The same cost distributions, relative per provider to the best-served languages, on one shared log axis."""
    present_panels = [p for p in _PROVIDER_PANELS if p["key"] in models]
    all_codes = set()
    for p in present_panels:
        all_codes.update(models[p["key"]]["token_parity"].keys())
    levels, unresolved = lang2tax.load_resource_levels(sorted(all_codes)) if all_codes else ({}, [])
    present_levels = sorted(set(levels.values())) if levels else list(range(6))

    color_names = {p["key"]: f"boxcolor{i}" for i, p in enumerate(_PROVIDER_PANELS)}
    preamble = [
        r"\documentclass{standalone}",
        r"\usepackage{pgfplots}",
        r"\pgfplotsset{compat=1.18}",
        r"\usepgfplotslibrary{statistics}",
    ]
    for p in _PROVIDER_PANELS:
        r_, g_, b_ = p["color"]
        preamble.append(r"\definecolor{%s}{RGB}{%d,%d,%d}" % (color_names[p["key"]], r_, g_, b_))

    panel_by_level_usd = tikz.panel_costs_by_level(models, present_panels, levels, reference_words)
    panel_by_level: dict[str, dict[int, list[float]]] = {}
    all_ratios: list[float] = []
    for panel in present_panels:
        by_level = panel_by_level_usd[panel["key"]]
        if not by_level:
            panel_by_level[panel["key"]] = {}
            continue
        anchor_level = max(by_level)  # this provider's highest resolved resource level
        anchor_mean = sum(by_level[anchor_level]) / len(by_level[anchor_level])
        rel = {lvl: [c / anchor_mean for c in costs] for lvl, costs in by_level.items()}
        panel_by_level[panel["key"]] = rel
        all_ratios.extend(v for vals in rel.values() for v in vals)

    shared_ymin, shared_ymax = tikz.log_ymin_ymax(all_ratios, default=(0.5, 10))
    ytick_opts = tikz.log_ytick_opts(shared_ymin, shared_ymax)
    x_max = len(present_levels) + 0.5

    body = []
    for i, panel in enumerate(_PROVIDER_PANELS):
        col = color_names[panel["key"]]
        xlabel_opt = [r"    xlabel={Linguistic resource level (Joshi et al. 2020)},"] if i >= 2 else []
        ylabel_opt = [r"    ylabel={Cost relative to best-served level},", r"    y label style={font=\scriptsize},"] if i % 2 == 0 else []
        body.append(r"\begin{minipage}[t]{0.48\linewidth}")
        body.append(r"\centering")
        if panel["key"] not in models:
            body += [
                r"\begin{tikzpicture}",
                r"\begin{axis}[",
                r"    width=\linewidth, height=%.1fcm," % API_COST_PANEL_HEIGHT_CM,
                r"    ymode=log, ymin=%g, ymax=%g," % (shared_ymin, shared_ymax),
                r"    xmin=0.5, xmax=6.5,",
                r"    title={%s}," % _panel_title(panel, models),
                r"    title style={font=\small\bfseries},",
                r"    xtick={1,2,3,4,5,6},",
                r"    xticklabels={0,1,2,3,4,5},",
                r"    x tick label style={font=\tiny},",
                *xlabel_opt,
                *ylabel_opt,
                r"    yticklabel style={font=\tiny},",
                *ytick_opts,
                r"    ymajorgrids=true, xmajorgrids=false, grid style={gray!25, line width=0.3pt},",
                r"    axis lines*=left, tick align=outside, major tick length=2pt, tick style={gray!70},",
                r"    boxplot/box extend=0.3,",
                r"]",
                r"\node[align=center, font=\footnotesize] at (axis cs:3.5,%.4g) {Pending evaluation\\results};"
                % math.sqrt(shared_ymin * shared_ymax),
                r"\end{axis}",
                r"\end{tikzpicture}",
            ]
        else:
            by_level = panel_by_level[panel["key"]]
            body += [
                r"\begin{tikzpicture}",
                r"\begin{axis}[",
                r"    boxplot/draw direction=y,",
                r"    width=\linewidth, height=%.1fcm," % API_COST_PANEL_HEIGHT_CM,
                r"    ymode=log, ymin=%g, ymax=%g," % (shared_ymin, shared_ymax),
                r"    xmin=0.5, xmax=%.1f," % x_max,
                r"    title={%s}," % _panel_title(panel, models),
                r"    title style={font=\small\bfseries},",
                r"    xtick={%s}," % ",".join(str(j + 1) for j in range(len(present_levels))),
                r"    xticklabels={%s}," % ",".join(str(l) for l in present_levels),
                r"    x tick label style={font=\tiny},",
                *xlabel_opt,
                *ylabel_opt,
                r"    yticklabel style={font=\tiny},",
                *ytick_opts,
                r"    ymajorgrids=true, xmajorgrids=false, grid style={gray!25, line width=0.3pt},",
                r"    axis lines*=left, tick align=outside, major tick length=2pt, tick style={gray!70},",
                r"    boxplot/box extend=0.3,",
                r"]",
                r"\addplot[dashed, gray, no markers] coordinates {(0.5,1) (%.1f,1)};" % x_max,
            ]
            for lvl in present_levels:
                vals = by_level.get(lvl, [])
                if not vals:
                    continue
                stats = tikz.boxplot_stats(vals)
                outlier_coords = " ".join(f"(0,{v:.6f})" for v in stats["outliers"])
                body.append(
                    r"\addplot+[boxplot prepared={median=%.6f,upper quartile=%.6f,lower quartile=%.6f,"
                    r"upper whisker=%.6f,lower whisker=%.6f},fill=%s!35,draw=%s,line width=0.6pt,mark=*,mark size=1.1pt,"
                    r"mark options={fill=%s,draw=%s}] coordinates {%s};"
                    % (
                        stats["median"], stats["q3"], stats["q1"], stats["whisker_hi"], stats["whisker_lo"],
                        col, col, col, col, outlier_coords,
                    )
                )
            body += [r"\end{axis}", r"\end{tikzpicture}"]
        body.append(r"\end{minipage}")
        body.append(r"\hfill" if i % 2 == 0 else r"\\[%.2fcm]" % API_COST_ROW_GAP_CM)

    full_tex = "\n".join(preamble + [r"\begin{document}"] + body + [r"\end{document}"])
    body_tex = "\n".join(body)
    with open(os.path.join(out_dir, "fig_api_cost_relative_body.tex"), "w", encoding="utf-8") as f:
        f.write(body_tex)
    return full_tex, unresolved


_FIGURE_SUBDIRS = {
    "spread_leaderboard": "spread_leaderboard",
    "landscape": "landscape",
    "heatmap": "heatmap",
    "unk_share": "unk_share",
    "resource_level": "resource_level",
    "api_cost": "api_cost",
    "api_cost_relative": "api_cost_relative",
    "api_cost_pricing_table": "api_cost_pricing_table",
    "tokenizer_summary_table": "tokenizer_summary_table",
    "resource_level_table": "resource_level_table",
    "coverage_table": "coverage_table",
    "languages_corpus_table": "languages_corpus_table",
}


def generate(
    results_path: str, out_dir: str, data_prefix: str | None = None,
    exclude: Iterable[str] | None = None, csv_out: str | None = None, unk_share_path: str | None = None,
) -> tuple[Rows, Families, list[str]]:
    """Write every figure into its own subdirectory of out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    base_prefix = out_dir.replace(os.sep, "/") if data_prefix is None else data_prefix
    if base_prefix and not base_prefix.endswith("/"):
        base_prefix += "/"

    def subdir(key: str) -> tuple[str, str]:
        path = os.path.join(out_dir, _FIGURE_SUBDIRS[key])
        # Clear outdated files from a prior run (files only, no recursion).
        if os.path.isdir(path):
            for fname in os.listdir(path):
                fpath = os.path.join(path, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
        os.makedirs(path, exist_ok=True)
        return path, f"{base_prefix}{_FIGURE_SUBDIRS[key]}/"

    leaderboard_dir, leaderboard_prefix = subdir("spread_leaderboard")
    landscape_dir, landscape_prefix = subdir("landscape")
    heatmap_dir, _heatmap_prefix = subdir("heatmap")
    resource_level_dir, resource_level_prefix = subdir("resource_level")
    api_cost_dir, _api_cost_prefix = subdir("api_cost")  # no external .dat files, prefix unused
    api_cost_relative_dir, _api_cost_relative_prefix = subdir("api_cost_relative")  # no .dat files either
    api_cost_pricing_table_dir, _api_cost_pricing_table_prefix = subdir("api_cost_pricing_table")
    summary_table_dir, _summary_table_prefix = subdir("tokenizer_summary_table")
    resource_level_table_dir, _resource_level_table_prefix = subdir("resource_level_table")
    coverage_table_dir, _coverage_table_prefix = subdir("coverage_table")
    languages_corpus_table_dir, _languages_corpus_table_prefix = subdir("languages_corpus_table")

    rows, models = load_rows(results_path, exclude=exclude)
    failed = load_failed(results_path)
    families = compute_families(rows)

    write_bar_data(rows, families, leaderboard_dir)
    write_scatter_data(rows, families, landscape_dir)
    tex1 = gen_spread_leaderboard_tex(rows, families, leaderboard_dir, data_prefix=leaderboard_prefix)
    tex2 = gen_landscape_tex(rows, families, landscape_dir, data_prefix=landscape_prefix)
    tex3, top_langs = gen_heatmap_tex(rows, models, families, heatmap_dir)
    if unk_share_path:  # optional: output/results/unk_share.json (scripts.analysis.compute_unk_share)
        with open(unk_share_path, encoding="utf-8") as f:
            unk_dir, _unk_prefix = subdir("unk_share")
            tikz.assert_well_formed(gen_unk_share_tex(json.load(f), models, top_langs, unk_dir), "fig_unk_share.tex")
    tex4, level_counts, unresolved_langs = gen_resource_level_tex(
        rows, models, families, resource_level_dir, data_prefix=resource_level_prefix
    )
    tex5, _unresolved_cost_langs = gen_api_cost_boxplot_tex(models, api_cost_dir)
    tex10, _unresolved_cost_rel_langs = gen_api_cost_relative_boxplot_tex(models, api_cost_relative_dir)
    tex9 = gen_api_cost_pricing_table_tex(models, api_cost_pricing_table_dir)
    tex6 = gen_tokenizer_summary_table_tex(rows, models, summary_table_dir)
    tex7 = gen_resource_level_table_tex(rows, models, resource_level_table_dir)
    tex8 = gen_coverage_table_tex(rows, models, failed, coverage_table_dir)
    tex11 = gen_languages_corpus_table_tex(rows, models, languages_corpus_table_dir)

    tikz.assert_well_formed(
        tex1, "fig_spread_leaderboard.tex",
        # Mirrors gen_spread_leaderboard_tex's column-count decision
        expected_tikzpictures=2 if len(rows) >= MIN_ROWS_FOR_TWO_COLUMN_LEADERBOARD else 1,
    )
    tikz.assert_well_formed(tex2, "fig_landscape.tex")
    tikz.assert_well_formed(tex3, "fig_heatmap.tex")
    tikz.assert_well_formed(tex4, "fig_resource_level.tex")
    tikz.assert_well_formed(tex5, "fig_api_cost.tex", expected_tikzpictures=4)
    tikz.assert_well_formed(tex10, "fig_api_cost_relative.tex", expected_tikzpictures=4)
    tikz.assert_well_formed(tex6, "fig_tokenizer_summary_table.tex", expected_tikzpictures=0)
    tikz.assert_well_formed(tex7, "fig_resource_level_table.tex", expected_tikzpictures=0)
    tikz.assert_well_formed(tex8, "fig_coverage_table.tex", expected_tikzpictures=0)
    tikz.assert_well_formed(tex11, "fig_languages_corpus_table.tex", expected_tikzpictures=0)
    tikz.assert_well_formed(tex9, "fig_api_cost_pricing_table.tex", expected_tikzpictures=0)

    print(f"{len(rows)} models, {len(families)} families, heatmap languages: {top_langs}")
    print(f"resource-level coverage: {sum(level_counts.values())} resolved {dict(sorted(level_counts.items()))}, "
          f"{len(unresolved_langs)} not in Joshi et al.'s taxonomy: {unresolved_langs}")
    if failed:
        print(f"{len(failed)} repo(s) failed to load entirely (see coverage_table/): {sorted(failed)}")
    print("wrote one subdirectory per figure under", out_dir, "-", ", ".join(_FIGURE_SUBDIRS.values()))

    if csv_out:
        write_full_csv(rows, models, csv_out)
        print(f"wrote full per-(tokenizer, language) CSV to {csv_out}")

    return rows, families, top_langs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate TikZ thesis figures from an evaluate.py result JSON."
    )
    parser.add_argument(
        "--input", type=str, default="output/results/hf_frontier_comparison.json",
        help="Results JSON with token_parity_spread.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="output/figures/tikz",
    )
    parser.add_argument(
        "--data-prefix", type=str, default=None,
        help="Path prefix of the .dat references (default: --output-dir).",
    )
    parser.add_argument(
        "--indigenous-panel", action="store_true",
        help="Draw the indigenous panel figures from an indigenous_panel result JSON.",
    )
    parser.add_argument(
        "--exclude", type=str, default=None,
        help="Comma-separated tokenizers to drop.",
    )
    parser.add_argument(
        "--exclude-reproduced-baselines", action="store_true",
        help="Also drop this project's reimplementations of other methods.",
    )
    parser.add_argument(
        "--csv-out", type=str, default=None,
        help="Also write per-language values to this CSV.",
    )
    parser.add_argument(
        "--unk-share", type=str, default=None,
        help="compute_unk_share JSON; adds the [UNK] heatmap.",
    )
    parser.add_argument(
        "--extra-parity-results", type=str, default=None,
        help="BOUQuET results JSON that adds Plains Cree syllabics to the indigenous panel figure.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    exclude = [n.strip() for n in args.exclude.split(",")] if args.exclude else None
    if args.exclude_reproduced_baselines:
        exclude = list(set(exclude or []) | _REPRODUCED_BASELINE_NAMES)
    if args.indigenous_panel:
        generate_indigenous_panel_figures(
            args.input, args.output_dir, data_prefix=args.data_prefix, exclude=exclude, extra_results_path=args.extra_parity_results,
        )
    else:
        generate(
            args.input, args.output_dir, data_prefix=args.data_prefix, exclude=exclude,
            csv_out=args.csv_out, unk_share_path=args.unk_share,
        )


if __name__ == "__main__":
    main()
