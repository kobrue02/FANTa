"""LaTeX table of mean BPE and FANTA benchmark accuracy, split by whether a language is among the 107 training languages."""

import argparse
import statistics

from common.data.languages import lang_codes
from scripts.figures import generate_benchmark_by_level as bench
from scripts.figures import generate_language_membership_table as membership

TASKS = [("XNLI", "xnli", "xnli_", "0.33", "acc,none"), ("XCOPA", "xcopa", "xcopa_", "0.50", "acc,none"), ("XStoryCloze", "xstorycloze", "xstorycloze_", "0.50", "acc,none"),
         ("Global PIQA", "global_piqa", "global_piqa_nonparallel_cloze_", "0.50", "acc,none"), ("SIB-200", "sib_in_language", "sib200_", "0.14", "acc,none"),
         ("MultiBLiMP", "multiblimp", "multiblimp_", "0.50", "acc,none"), ("mHellaSwag", "mhellaswag", "hellaswag_", "0.25", "acc_norm,none")]


def cells(bpe: list[float], fanta: list[float]) -> str:
    if not bpe:
        return "-- & -- & --"
    b, f = statistics.mean(bpe), statistics.mean(fanta)
    fmt = lambda x, best: f"\\textbf{{{x:.3f}}}" if best else f"{x:.3f}"  # noqa: E731
    return f"{len(bpe)} & {fmt(b, b >= f)} & {fmt(f, f > b)}"


def pair(bpe: list[float], fanta: list[float]) -> str:
    b, f = statistics.mean(bpe), statistics.mean(fanta)
    fmt = lambda x, best: f"\\textbf{{{x:.3f}}}" if best else f"{x:.3f}"  # noqa: E731
    return f"{fmt(b, b >= f)} & {fmt(f, f > b)}"


def build(directory: str) -> str:
    pretrain = membership.membership()["pretrain"]
    norm = lang_codes.Normalizer(None)
    in_set = lambda key: (norm.key(key) or key) in pretrain  # noqa: E731
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule", r" & & \multicolumn{2}{c}{All} & \multicolumn{3}{c}{Among the 107} & \multicolumn{3}{c}{Outside the 107} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}", r"Task & Chance & BPE & FANTa & \# Langs & BPE & FANTa & \# Langs & BPE & FANTa \\", r"\midrule"]
    for title, task, prefix, chance, metric in TASKS:
        b, f = (bench.accuracies(f"{directory}/{m}_final_lm_{task}.json", prefix, metric) for m in ("bpe", "fanta"))
        keys = [k for k in b if k in f]
        inside, outside = [k for k in keys if in_set(k)], [k for k in keys if not in_set(k)]
        lines.append(f"{title} & {chance} & {pair([b[k] for k in keys], [f[k] for k in keys])} & {cells([b[k] for k in inside], [f[k] for k in inside])} & {cells([b[k] for k in outside], [f[k] for k in outside])} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="LaTeX table of harness accuracy inside and outside the training languages.")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(build(bench.DIR))


if __name__ == "__main__":
    main()
