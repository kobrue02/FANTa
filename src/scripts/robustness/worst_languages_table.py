"""LaTeX table of the 20 languages with the highest FANTA token parity when OOV spans are charged per byte."""

import argparse
import json

import langcodes

from common.data.languages import lang_codes

SCRIPTS = {"Mymr": "Myanmar", "Olck": "Ol Chiki", "Tibt": "Tibetan", "Deva": "Devanagari", "Mlym": "Malayalam", "Copt": "Coptic", "Tfng": "Tifinagh",
           "Khmr": "Khmer", "Taml": "Tamil", "Knda": "Kannada", "Telu": "Telugu", "Geor": "Georgian", "Thai": "Thai", "Laoo": "Lao", "Cans": "Canadian syllabics"}

ACCOUNTING = "output/results/robustness/mid/accounting_fanta.json"
COMPARISON = "output/results/all_tokenizers_comparison.json"
TOP = 20


def build(accounting_path: str, comparison_path: str, top: int) -> str:
    acc = json.load(open(accounting_path, encoding="utf-8"))["fanta"]["bouquet_test"]
    codes = list(json.load(open(comparison_path, encoding="utf-8"))["fanta"]["token_parity"])
    by_canonical: dict[str, str] = {}
    for code in codes:
        by_canonical.setdefault(lang_codes.normalize(code).canonical, code)
    charged, headline = acc["charged"]["parity"], acc["headline"]["parity"]
    lines = [r"\begin{tabular}{llcrr}", r"\toprule", r"Language & Script & In mix & One token per span & One token per byte \\", r"\midrule"]
    for key in sorted(charged, key=lambda k: -charged[k])[:top]:
        code = by_canonical.get(key, key)
        lang, _, script = code.partition("_")
        name = langcodes.Language.get(lang).language_name().replace(" (individual language)", "")
        in_mix = "yes" if lang_codes.normalize(key).in_mix else "no"
        lines.append(f"{name} & {SCRIPTS.get(script, script)} & {in_mix} & {headline[key]:.2f} & {charged[key]:.2f} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="LaTeX table of the languages with the highest byte-charged FANTA parity.")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(build(ACCOUNTING, COMPARISON, TOP))


if __name__ == "__main__":
    main()
