"""LaTeX table of MultiBLiMP accuracy per resource level with the paired FANTA-BPE difference and bootstrap interval."""

import argparse
import functools
from collections import defaultdict

import numpy as np

from scripts.figures.generate_benchmark_by_level import DIR, accuracies, bootstrap_ci, level_of


def build(directory: str, n_boot: int = 4000, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    ci = functools.partial(bootstrap_ci, rng=rng, n_boot=n_boot)
    b, f = (accuracies(f"{directory}/{m}_final_lm_multiblimp.json", "multiblimp_") for m in ("bpe", "fanta"))
    langs = [k for k in b if k in f]
    by = defaultdict(list)
    for k in langs:
        if level_of(k) is not None:
            by[level_of(k)].append(k)
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule", r"Level & Languages & BPE & FANTa & Difference \\", r"\midrule"]
    for lv in sorted(by):
        d = [f[k] - b[k] for k in by[lv]]
        lo, hi = ci(d)
        lines.append(f"{lv} & {len(d)} & {np.mean([b[k] for k in by[lv]]):.3f} & {np.mean([f[k] for k in by[lv]]):.3f} & {np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] \\\\")
    low = [f[k] - b[k] for k in langs if level_of(k) in (0, 1)]
    high = [f[k] - b[k] for k in langs if level_of(k) in (3, 4, 5)]
    dm = [rng.choice(low, len(low)).mean() - rng.choice(high, len(high)).mean() for _ in range(n_boot)]
    lines += [r"\midrule", f"0--1 minus 3--5 & {len(low)} / {len(high)} & & & {np.mean(low) - np.mean(high):+.3f} [{np.percentile(dm, 2.5):+.3f}, {np.percentile(dm, 97.5):+.3f}] \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="LaTeX table of MultiBLiMP accuracy by resource level.")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(build(DIR))


if __name__ == "__main__":
    main()
