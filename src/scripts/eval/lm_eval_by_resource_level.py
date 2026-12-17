"""Group cli_lm_eval accuracies by Joshi resource level, per benchmark family and label."""

import argparse
import re
import statistics
from collections import defaultdict

import langcodes

from common.data.languages import lang2tax, lang_codes
from scripts.eval import combine_decoder_results
from scripts import constants

LOW_LEVELS, HIGH_LEVELS = constants.LOW_LEVELS, constants.HIGH_LEVELS
LEVEL_FALLBACK = {"zho_Hans": "cmn_Hani", "zho_Hant": "cmn_Hani"}  # codes lang2tax cannot resolve, as Mandarin Chinese
FLORES = re.compile(r"^[a-z]{3}_[A-Za-z]{4}$")
ISO = re.compile(r"^[a-z]{2,3}$")
# (task-name prefix, family, chance accuracy, language-code kind); longest prefix wins
FAMILIES = [
    ("sib200_", "sib200", 1 / 7, FLORES), ("belebele_", "belebele", 1 / 4, FLORES), ("global_mmlu_", "global_mmlu", 1 / 4, ISO),
    ("xnli_", "xnli", 1 / 3, ISO), ("xcopa_", "xcopa", 1 / 2, ISO), ("xstorycloze_", "xstorycloze", 1 / 2, ISO),
    ("global_piqa_nonparallel_cloze_", "global_piqa", 1 / 2, FLORES), ("global_piqa_parallel_cloze_", "global_piqa_par", 1 / 2, FLORES),
    ("lambada_openai_mt_", "lambada", 0.0, ISO),
]
CHANCE = {family: chance for _, family, chance, _ in FAMILIES}


def parse_task(task: str) -> tuple[str, str] | None:
    """Return (family, lang_Script code) for a per-language task name, else None."""
    for prefix, family, _, kind in sorted(FAMILIES, key=lambda f: -len(f[0])):
        if task.startswith(prefix):
            rest = task[len(prefix):]
            if not kind.match(rest):
                return None
            if kind is FLORES:
                lang, script = rest.split("_")
                return family, f"{lang}_{script.capitalize()}"
            return family, f"{rest}_{langcodes.Language.get(rest).maximize().script}"
    return None


def accuracy(metrics: dict) -> float | None:
    for key in ("acc,none", "acc"):
        if isinstance(metrics.get(key), (int, float)):
            return float(metrics[key])
    return None


def by_level(results: dict[str, dict]) -> tuple[dict[str, dict[int, list[float]]], dict[str, list[str]]]:
    """Return {family: {level: [accuracies]}} and {family: [codes without a level]}."""
    levels: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    unresolved: dict[str, list[str]] = defaultdict(list)
    for task, metrics in results.items():
        if str(task).startswith("_"):
            continue
        parsed = parse_task(task)
        acc = accuracy(metrics)
        if parsed is None or acc is None:
            continue
        family, code = parsed
        level = lang2tax.resolve(code)
        if level is None and code in LEVEL_FALLBACK:
            level = lang2tax.resolve(LEVEL_FALLBACK[code])
        if level is None:
            unresolved[family].append(code)
        else:
            levels[family][level].append(acc)
    return levels, unresolved


def canonical_report(results: dict[str, dict]) -> dict[str, dict[str, str | None]]:
    """Return {family: {benchmark code: canonical mix key or None}} for every per-language task."""
    out: dict[str, dict[str, str | None]] = defaultdict(dict)
    for task in results:
        parsed = None if str(task).startswith("_") else parse_task(task)
        if parsed:
            out[parsed[0]][parsed[1]] = lang_codes.normalize(parsed[1], source_hint=parsed[0]).canonical
    return out


def render_normalization(results: dict[str, dict]) -> list[str]:
    """Report lines on how each family's codes mapped to canonical keys."""
    lines = []
    for family, codes in sorted(canonical_report(results).items()):
        renamed = {c: k for c, k in codes.items() if k and k != c}
        none = sorted(c for c, k in codes.items() if not k)
        lines.append(f"  {family}: {len(codes)} codes, {len(renamed)} renamed to canonical keys, {len(none)} without one"
                     + (f" ({', '.join(none)})" if none else ""))
    return lines


def summarize(per_level: dict[int, list[float]]) -> dict[str, float]:
    """Mean accuracy per level, pooled over levels 0-2 and 3-5, and the high-minus-low gap."""
    pooled = lambda lv: [a for level in lv for a in per_level.get(level, [])]  # noqa: E731
    low, high = pooled(LOW_LEVELS), pooled(HIGH_LEVELS)
    out = {f"L{level}": statistics.fmean(v) for level, v in sorted(per_level.items()) if v}
    out.update(n=sum(len(v) for v in per_level.values()), low=statistics.fmean(low) if low else float("nan"),
               high=statistics.fmean(high) if high else float("nan"))
    out["gap"] = out["high"] - out["low"]
    return out


def render(combined: dict[str, dict[str, dict]]) -> str:
    lines = [f"{'label':14s}{'family':14s}{'n':>4s}{'chance':>8s} " + " ".join(f"{'L' + str(i):>6s}" for i in range(6)) + f"{'low0-2':>8s}{'high3-5':>8s}{'gap':>7s}"]
    for label, results in combined.items():
        levels, unresolved = by_level(results)
        lines.append(f"{label}: language-key normalisation (lang_codes):")
        lines.extend(render_normalization(results))
        for family in sorted(levels):
            s = summarize(levels[family])
            cells = " ".join(f"{s[f'L{i}']:6.3f}" if f"L{i}" in s else f"{'-':>6s}" for i in range(6))
            lines.append(f"{label:14s}{family:14s}{s['n']:4d}{CHANCE[family]:8.3f} {cells}{s['low']:8.3f}{s['high']:8.3f}{s['gap']:7.3f}")
        for family, codes in unresolved.items():
            lines.append(f"{label:14s}{family:14s}  left out (no resource level): {', '.join(sorted(set(codes)))}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Group cli_lm_eval accuracies by Joshi resource level.")
    p.add_argument("--input", nargs="+", required=True, help="cli_lm_eval result JSONs.")
    args = p.parse_args(argv)
    print(render(combine_decoder_results.combine_decoder_results(args.input)))


if __name__ == "__main__":
    main()
