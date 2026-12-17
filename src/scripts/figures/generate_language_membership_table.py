"""Appendix table of every language in any thesis dataset with a tick per data role, grouped by resource level."""

import argparse
import json
import os

import langcodes

from common.data.languages import lang_codes
from scripts.analysis.resource_level_downstream import level_of
from scripts.figures import generate_benchmark_by_level as bench
from scripts import constants

TOK_EVAL = "output/results/exp/aligned_v3/tok_eval/m5_a0.2_s0.json"
TRAINING_DATA = "output/results/training_data_by_level.json"
CONTEXT_EFFECT = "output/results/oov_context_effect.json"
BOUQUET_STEMS = constants.BOUQUET_STEMS
EVAL_DIR = constants.EVAL_2P6B_DIR
TASKS = {"xnli": "xnli_", "xcopa": "xcopa_", "xstorycloze": "xstorycloze_", "global_piqa": "global_piqa_nonparallel_cloze_",
         "sib_in_language": "sib200_", "multiblimp": "multiblimp_", "mhellaswag": "hellaswag_"}
COLUMNS = ("parallel", "pretrain", "morph_trained", "morph_eval_only", "bouquet", "flores", "benchmark")  # FANTa first, then morphology, then evaluation
NAME_OVERRIDES = {"Nepali (individual language)": "Nepali", "Odia (individual language)": "Odia", "Swahili (individual language)": "Swahili",
                  "Bangla": "Bengali", "Filipino": "Filipino (Tagalog)"}

OUT_DIR = "output/figures/language_membership"


def flores_devtest_keys() -> set[str]:
    """The 228 devtest entries of the FLORES+ revision 1147e2dc59 used by the later analyses; tok-eval files hold fewer."""
    return set(json.load(open(CONTEXT_EFFECT, encoding="utf-8"))["per_language"]) | {"eng_Latn"}


def membership() -> dict[str, set[str]]:
    norm = lang_codes.Normalizer(None)
    canon = lambda raw: norm.key(raw) or raw  # noqa: E731  (unmappable raw keys stay as they are and are reported by `unmapped`)
    data = json.load(open(TRAINING_DATA, encoding="utf-8"))["per_language"]
    raw = json.load(open(TOK_EVAL, encoding="utf-8"))
    protocol = raw["_provenance"]["eval"]["morphology_protocol"]
    total, scored = protocol["n_words_total"], protocol["n_words_scored"]
    stems = [line.strip() for line in open(BOUQUET_STEMS, encoding="utf-8") if line.strip() and not line.startswith("#")]
    sets = {"pretrain": {canon(k) for k in data["non_parallel"]}, "parallel": {canon(k) for k in data["parallel"]},
            "morph_eval_only": {canon(k) for k in total if scored[k] == total[k]}, "morph_trained": {canon(k) for k in total if scored[k] != total[k]},
            "bouquet": {canon(s) for s in stems}, "flores": {canon(k) for k in flores_devtest_keys()}}
    langs: set[str] = set()
    for tag, prefix in TASKS.items():
        results = json.load(open(f"{EVAL_DIR}/fanta_final_lm_{tag}.json", encoding="utf-8"))["results"]
        for key, value in results.items():
            if isinstance(value, dict) and key not in bench.GROUP_ROWS and key.startswith(prefix) and ("acc,none" in value or "acc_norm,none" in value):
                langs.add(canon(bench.lang_key(prefix, key.removeprefix(prefix))))
    sets["benchmark"] = langs
    return sets


def display_name(key: str) -> str:
    if key == "hbs":  # langcodes maps the Serbo-Croatian macrolanguage code to Serbian, which would collide with `sr`
        return "Serbo-Croatian"
    std, script = lang_codes._langcodes_forms(key.split("_")[0])
    name = langcodes.Language.get(std).language_name()
    name = NAME_OVERRIDES.get(name, name).replace(" (individual language)", "")
    if name == std:  # langcodes does not know it (dialect codes such as apc_nort3139), so use the raw key
        return key.replace("_", " ")
    return f"{name} ({key.split('_', 1)[1]})" if "_" in key else name


def rows(sets: dict[str, set[str]]) -> list[tuple]:
    out = []
    for key in sorted(set().union(*sets.values())):
        level = level_of(key)
        out.append((-1 if level is None else level, display_name(key).lower(), display_name(key), key, level, tuple(key in sets[c] for c in COLUMNS)))
    return sorted(out, key=lambda r: (r[0] < 0, r[0], r[1]))


def render(table: list[tuple]) -> str:
    head = (r"Language & \shortstack{FANTa\\parallel} & \shortstack{FANTa\\text} & \shortstack{Morph.\\train} & \shortstack{Morph.\\eval} "
            r"& BOUQuET & FLORES+ & Bench. \\")
    lines = [r'\providecommand{\tick}{{\ttfamily\normalsize\char"2713}}', r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\setlength{\LTcapwidth}{\textwidth}",
             r"\begin{longtable}{>{\raggedright\arraybackslash}p{4.4cm}|c|c|c|c|c|c|c}",
             r"\caption{\languagemembershipcaption}\label{tab:language-membership}\\", r"\toprule", head, r"\midrule", r"\endfirsthead",
             r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    current, first = object(), True
    for _, _, name, key, level, flags in table:
        if level != current:
            current = level
            label = "no level in the taxonomy" if level is None else f"Level {level}"
            lines += ["" if first else r"\midrule", rf"\multicolumn{{8}}{{l}}{{\textit{{{label}}}}} \\", r"\addlinespace[1pt]"]
            first = False
        cells = " & ".join(r"\tick" if f else "" for f in flags)
        lines.append(f"{name.replace('&', r'\&')} & {cells} \\\\")
    lines.append(r"\end{longtable}")
    return "\n".join(line for line in lines if line != "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Appendix table of which data roles use each language.")
    parser.parse_args()
    sets = membership()
    table = rows(sets)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "fig_language_membership_body.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(table) + "\n")
    print(f"wrote {path}: {len(table)} languages")
    for column in COLUMNS:
        print(f"  {column:16s} {len(sets[column]):3d}")
    print("  without a Joshi level:", sum(1 for r in table if r[4] is None))


if __name__ == "__main__":
    main()
