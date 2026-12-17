"""Appendix table of whole-word spans per script on FLORES+ devtest."""

import argparse
import json
import os
import statistics

INDIC = {"Beng", "Gujr", "Guru", "Knda", "Mlym", "Orya", "Sinh", "Taml", "Telu"}  # Brahmic scripts other than Devanagari with a language of their own here
GROUPS = [("Latin", {"Latn"}), ("Arabic", {"Arab"}), ("Cyrillic", {"Cyrl"}), ("Devanagari", {"Deva"}), ("Other Indic scripts", INDIC)]

RESULTS = "output/results/whole_word_spans.json"
OUT_DIR = "output/figures/whole_word_spans"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def group_of(key: str) -> str:
    script = key.split("_")[1]
    return next((name for name, scripts in GROUPS if script in scripts), "All other scripts")


def table(d: dict) -> str:
    members: dict[str, list[str]] = {name: [] for name, _ in GROUPS} | {"All other scripts": []}
    for lang in d["kept"]:
        members[group_of(lang)].append(lang)
    rows = ""
    for name, langs in members.items():
        f = [d["per_language"][k]["fanta"] for k in langs]
        b = [d["per_language"][k]["bpe"] for k in langs]
        mean = lambda xs, key: statistics.mean(x[key] for x in xs)  # noqa: E731
        rows += f"{name} & {len(langs)} & {pct(mean(f, 'exact'))} & {pct(mean(f, 'exact_in_vocab'))} & {pct(mean(b, 'exact'))} \\\\\n"
    agg = d["aggregate"]
    f, b = agg["fanta"]["macro"], agg["bpe"]["macro"]
    foot = f"All languages (macro average) & {len(d['kept'])} & {pct(f['exact'])} & {pct(f['exact_in_vocab'])} & {pct(b['exact'])} \\\\\n"
    head = ("Script & Languages & \\multicolumn{2}{c}{FANTa (\\%)} & BPE (\\%) \\\\\n\\cmidrule(lr){3-4}\n"
            " & & single span & in vocabulary & single token \\\\\n")
    return ("\\begin{table}[htbp]\n\\centering\n\\begin{tabular}{lrrrr}\n\\toprule\n" + head + "\\midrule\n" + rows + "\\midrule\n" + foot
            + "\\bottomrule\n\\end{tabular}\n\\caption{\\wholewordcaption}\n\\label{tab:whole-word-spans}\n\\end{table}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Appendix table of whole-word spans per script.")
    p.parse_args()
    with open(RESULTS, encoding="utf-8") as f:
        d = json.load(f)
    tex = table(d)
    assert tex.count("{") == tex.count("}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fig_whole_word_spans_body.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"wrote {len(d['kept'])} languages in {len(GROUPS) + 1} script groups to {OUT_DIR}")


if __name__ == "__main__":
    main()
