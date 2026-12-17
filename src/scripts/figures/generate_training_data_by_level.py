"""FANTA training samples per resource level, split into non-parallel and parallel data."""

import argparse
import json
import os
from collections import Counter

from common.data.spec import loader
from common.data.spec.schema import load_spec
from scripts.analysis.resource_level_downstream import level_of
from scripts import constants

ROLES = {"non_parallel": "tokenizer_train_text", "parallel": "tokenizer_train_anchor"}
LEVELS = constants.LEVELS

OUT_JSON = "output/results/training_data_by_level.json"
OUT_DIR = "output/figures/training_data_by_level"


def count_samples(spec, role: str) -> tuple[Counter, Counter]:  # type: ignore[no-untyped-def]
    """Return (samples, sentences) per language of `role`; an item adds 1/len(group) samples to each language of its group."""
    samples: Counter = Counter()
    sentences: Counter = Counter()
    for item in loader.iter_role(spec, role, order="by_language"):  # one open stream at a time (the interleaved order holds 107)
        for lang in item.group:
            samples[lang] += 1 / len(item.group)
            sentences[lang] += 1
    return samples, sentences


def by_level(counts: Counter, levels: dict[str, int]) -> dict[int, float]:
    out = {lvl: 0.0 for lvl in LEVELS}
    for lang, n in counts.items():
        if lang in levels:
            out[levels[lang]] += n
    return out


def resolve_levels(languages: list[str]) -> tuple[dict[str, int], list[str]]:
    """Level of every language key (`level_of` maps `en` or `als` to the taxonomy's `lang_Script`)."""
    levels = {lang: lvl for lang in languages if (lvl := level_of(lang)) is not None}
    return levels, [lang for lang in languages if lang not in levels]


def figure_body(rows: dict[int, dict[str, float]], n_langs: dict[int, int]) -> str:
    ticks = ",".join(str(l) for l in LEVELS)
    labels = ",".join("{%d\\\\{\\tiny(%d lang.)}}" % (l, n_langs[l]) for l in LEVELS)
    plots = []
    for key, color, name in (("non_parallel", "colDataA", "Non-parallel (text set)"), ("parallel", "colDataB", "Parallel (anchor set)")):
        coords = " ".join("(%d,%d)" % (l, round(rows[l][key])) for l in LEVELS)
        plots.append(r"\addplot+[ybar stacked, fill=%s, draw=%s] coordinates {%s};" % (color, color, coords))
        plots.append(r"\addlegendentry{%s}" % name)
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    ybar stacked, bar width=18pt,",
        r"    xtick={%s}, xticklabels={%s}, xticklabel style={align=center}," % (ticks, labels),
        r"    xlabel={Resource level}, ylabel={Training samples}, ymin=0, scaled y ticks=false,",
        r"    yticklabel={\pgfmathprintnumber[fixed, precision=0, 1000 sep={\,}]{\tick}},",
        r"]",
        *plots,
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def main() -> None:
    p = argparse.ArgumentParser(description="FANTA training samples per resource level.")
    p.add_argument("--spec", default="configs/data/mix_mid.yml")
    p.add_argument("--render-only", action="store_true", help="Redraw the figure from the saved JSON.")
    args = p.parse_args()
    if args.render_only:
        with open(OUT_JSON, encoding="utf-8") as f:
            saved = json.load(f)
        rows = {int(l): v for l, v in saved["by_level"].items()}
        n_langs = {int(l): n for l, n in saved["languages_per_level"].items()}
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, "fig_training_data_by_level_body.tex"), "w", encoding="utf-8") as f:
            f.write(figure_body(rows, n_langs))
        print(f"redrew the figure from {OUT_JSON}")
        return
    spec = load_spec(args.spec)
    counted = {kind: count_samples(spec, role) for kind, role in ROLES.items()}
    per_lang = {kind: c[0] for kind, c in counted.items()}
    sentences = {kind: c[1] for kind, c in counted.items()}
    for kind, c in per_lang.items():
        print(f"{kind}: {sum(c.values()):,.0f} samples ({sum(sentences[kind].values()):,} sentences) in {len(c)} languages", flush=True)
    languages = sorted(set().union(*per_lang.values()))
    levels, unresolved = resolve_levels(languages)
    rows = {lvl: {kind: v for kind, v in ((k, by_level(c, levels)[lvl]) for k, c in per_lang.items())} for lvl in LEVELS}
    n_langs = {lvl: sum(1 for l in levels.values() if l == lvl) for lvl in LEVELS}
    lost = {kind: sum(n for lang, n in c.items() if lang not in levels) for kind, c in per_lang.items()}
    print(f"{len(unresolved)} languages without a level, { {k: round(v) for k, v in lost.items()} } samples not shown: {unresolved}", flush=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"spec": args.spec, "by_level": rows, "languages_per_level": n_langs, "unresolved": unresolved,
                   "samples_without_level": lost, "per_language": {k: dict(c) for k, c in per_lang.items()},
                   "per_language_sentences": {k: dict(c) for k, c in sentences.items()}}, f, indent=1)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fig_training_data_by_level_body.tex"), "w", encoding="utf-8") as f:
        f.write(figure_body(rows, n_langs))
    for lvl in LEVELS:
        print(f"level {lvl}: {n_langs[lvl]:3d} languages, non-parallel {rows[lvl]['non_parallel']:>9,.0f}, parallel {rows[lvl]['parallel']:>9,.0f}")


if __name__ == "__main__":
    main()
