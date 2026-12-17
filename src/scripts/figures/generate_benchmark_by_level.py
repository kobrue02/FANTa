"""Accuracy of the two 2.6B models on the harness tasks by Joshi resource level."""

import argparse
import functools
import json
import math
import os
from collections import defaultdict

import numpy as np

from scripts.analysis.resource_level_downstream import level_of
from scripts import constants

DIR = constants.EVAL_2P6B_DIR
# (title, job tag, subtask prefix, chance level, metric); mHellaSwag uses the length-normalized accuracy
PANELS = (("SIB-200 (8-shot, in-language)", "sib_in_language", "sib200_", 1 / 7, "acc,none"), ("XNLI (8-shot)", "xnli", "xnli_", 1 / 3, "acc,none"),
          ("MultiBLiMP", "multiblimp", "multiblimp_", 0.5, "acc,none"), ("mHellaSwag (8-shot)", "mhellaswag", "hellaswag_", 0.25, "acc_norm,none"))
GROUP_ROWS = {"xnli", "sib200", "multiblimp", "hellaswag", "hellaswag_multilingual", "xcopa", "xstorycloze", "global_piqa_nonparallel_cloze"}

OUT_DIR = "output/figures/benchmark_by_level"


def accuracies(path: str, prefix: str, metric: str = "acc,none") -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        results = json.load(f)["results"]
    return {lang_key(prefix, k.removeprefix(prefix)): v[metric] for k, v in results.items() if isinstance(v, dict) and metric in v and k not in GROUP_ROWS}


def lang_key(prefix: str, rest: str) -> str:
    """Language key of a subtask for `level_of` (Global PIQA spells the script in lower case)."""
    if prefix.startswith("global_piqa") and "_" in rest:
        lang, script = rest.rsplit("_", 1)
        return f"{lang}_{script.capitalize()}"
    return rest


def means_by_level(acc: dict[str, float]) -> dict[int, tuple[float, int]]:
    """Return {level: (mean accuracy, languages)} over the languages that have a level."""
    by = defaultdict(list)
    for lang, a in acc.items():
        lv = level_of(lang)
        if lv is not None:
            by[lv].append(a)
    return {lv: (sum(v) / len(v), len(v)) for lv, v in sorted(by.items())}


def panel(title: str, bpe: dict[int, tuple[float, int]], fanta: dict[int, tuple[float, int]], chance: float, legend: bool) -> str:
    levels = [lv for lv in bpe if lv in fanta]
    coords = ",".join(str(lv) for lv in levels)
    pts = lambda m: " ".join(f"({lv},{m[lv][0]:.4f})" for lv in levels)  # noqa: E731
    ticks = ",".join(f"{lv}" for lv in levels)
    ymax = max(0.45, math.ceil(max(m[lv][0] for m in (bpe, fanta) for lv in levels) * 1.04 * 20) / 20)  # room for the legend in a low panel; MultiBLiMP reaches 0.93
    lines = [r"\begin{minipage}[t]{0.48\linewidth}", r"\centering", r"\begin{tikzpicture}", r"\begin{axis}[",
             f"    hs minipanel, ybar=1pt, bar width=5pt, symbolic x coords={{{coords}}}, xtick={{{ticks}}}, enlarge x limits=0.15, ymin=0, ymax={ymax:.2f},",
             f"    title={{{title}}}, xlabel={{Resource level}}, ylabel={{Accuracy}},", r"]",
             f"\\addplot[hs bar bpe] coordinates {{{pts(bpe)}}};", f"\\addplot[hs bar ours] coordinates {{{pts(fanta)}}};",
             f"\\draw[colRef, line width=0.55pt, dashed] (rel axis cs:0,{chance / ymax:.4f}) -- (rel axis cs:1,{chance / ymax:.4f});"]  # a line over the whole panel: an \\addplot between two levels is drawn as a bar there (ybar)
    if legend:
        lines.insert(lines.index(r"]") + 0, "    legend style={at={(0.03,0.97)}, anchor=north west, legend columns=1},")  # inside the panel: above the axis it runs into the title
        lines += [r"\addlegendentry{BPE}", r"\addlegendentry{FANTa}"]
    return "\n".join(lines + [r"\end{axis}", r"\end{tikzpicture}", r"\end{minipage}"])


def figure(directory: str = DIR) -> str:
    parts = []
    for title, task, prefix, chance, metric in PANELS:
        paths = [f"{directory}/{m}_final_lm_{task}.json" for m in ("bpe", "fanta")]
        if not all(os.path.exists(p) for p in paths):
            continue  # a task without results gets no panel
        b, f = (means_by_level(accuracies(p, prefix, metric)) for p in paths)
        parts.append(panel(title, b, f, chance, legend=not parts))
    rows = ["\n\\hfill\n".join(parts[i:i + 2]) for i in range(0, len(parts), 2)]
    return "\n\n\\vspace{1.5ex}\n\n".join(rows)


def bootstrap_ci(d: list[float], rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean of `d`."""
    return tuple(np.percentile([rng.choice(d, len(d)).mean() for _ in range(n_boot)], (2.5, 97.5)))


def summary(directory: str = DIR, n_boot: int = 4000, seed: int = 0) -> str:
    """Per task: both mean accuracies, the paired difference and win share, overall and per level."""
    rng = np.random.default_rng(seed)
    ci = functools.partial(bootstrap_ci, rng=rng, n_boot=n_boot)
    tasks = PANELS + (("SIB-200 (zero-shot)", "sib_zero_shot", "sib200_", 1 / 7, "acc,none"), ("Global PIQA (cloze)", "global_piqa", "global_piqa_nonparallel_cloze_", 0.5, "acc,none"),
                      ("XCOPA", "xcopa", "xcopa_", 0.5, "acc,none"), ("XStoryCloze", "xstorycloze", "xstorycloze_", 0.5, "acc,none"))
    out = []
    for title, task, prefix, chance, metric in tasks:
        paths = [f"{directory}/{m}_final_lm_{task}.json" for m in ("bpe", "fanta")]
        if not all(os.path.exists(p) for p in paths):
            out.append(f"== {title}: results missing")
            continue
        b, f = (accuracies(p, prefix, metric) for p in paths)
        langs = [k for k in b if k in f]
        d = [f[k] - b[k] for k in langs]
        out.append(f"== {title}: {len(langs)} languages, chance {chance:.3f} | BPE {np.mean([b[k] for k in langs]):.3f} FANTa {np.mean([f[k] for k in langs]):.3f} "
                   f"diff {np.mean(d):+.3f} | FANTa higher in {sum(x > 0 for x in d)}, tie {sum(x == 0 for x in d)}")
        by = defaultdict(list)
        for k in langs:
            lv = level_of(k)
            if lv is not None:
                by[lv].append(k)
        for lv in sorted(by):
            dl = [f[k] - b[k] for k in by[lv]]
            lo, hi = ci(dl)
            out.append(f"   level {lv} n={len(dl):3d} BPE {np.mean([b[k] for k in by[lv]]):.3f} FANTa {np.mean([f[k] for k in by[lv]]):.3f} diff {np.mean(dl):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        low = [f[k] - b[k] for k in langs if level_of(k) in (0, 1)]
        high = [f[k] - b[k] for k in langs if level_of(k) in (3, 4, 5)]
        if low and high:
            dm = [rng.choice(low, len(low)).mean() - rng.choice(high, len(high)).mean() for _ in range(n_boot)]
            out.append(f"   levels 0-1 (n={len(low)}) minus 3-5 (n={len(high)}): {np.mean(low) - np.mean(high):+.3f} [{np.percentile(dm, 2.5):+.3f}, {np.percentile(dm, 97.5):+.3f}]")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Harness task accuracy of the two 2.6B models by resource level.")
    p.add_argument("--summary", action="store_true", help="Print the numbers instead of writing the figure.")
    args = p.parse_args()
    if args.summary:
        print(summary(DIR))
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "fig_benchmark_by_level_body.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(figure(DIR))
    print("wrote", path)


if __name__ == "__main__":
    main()
