"""LaTeX tables and quoted numbers for the section on language model quality by resource level."""

import argparse
import os
from collections import defaultdict

import numpy as np

from scripts.analysis.resource_level_downstream import ROOT, level_of, load_json, seed_mean, sib_decoder, sib_encoder
from common.eval import metrics
from scripts import constants

LEVELS = constants.LEVELS

DEFAULT_FANTA = "m5_a0.2.decoder"
DEFAULT_BPE = "bpe.decoder"
SOURCE = "fineweb2"
ENGLISH_SOURCE = "fineweb_edu_en"
SEED = "s0"
SIB_SEEDS = ["s0", "s1"]


def group_by_level(langs) -> dict[int, list[str]]:  # type: ignore[no-untyped-def]
    groups: dict[int, list[str]] = defaultdict(list)
    for lang in sorted(langs):
        if (lvl := level_of(lang)) is not None:
            groups[lvl].append(lang)
    return groups


def level_means(values: dict[str, float], groups: dict[int, list[str]]) -> list[float]:
    """Mean over the languages of each level, then over all grouped languages (last entry)."""
    out = [float(np.mean([values[l] for l in groups[v]])) if groups.get(v) else float("nan") for v in LEVELS]
    allg = [l for v in LEVELS for l in groups.get(v, [])]
    return out + [float(np.mean([values[l] for l in allg]))]


def bpb_file(model: str, source: str, english: str | None = None) -> dict | None:
    """Per-language entries of one held-out source; `english` adds the `en` entry of a second source (FineWeb-2 has no English)."""
    d = load_json(f"{ROOT}/bpb/{model}_{source}.json")
    if d is None:
        return None
    langs = dict(d["languages"])
    if english and "en" not in langs and (e := load_json(f"{ROOT}/bpb/{model}_{english}.json")) is not None:
        langs["en"] = e["languages"]["en"]
    return langs


def fmt(vals: list[float], nd: int = 3) -> str:
    return " & ".join("--" if np.isnan(v) else f"{v:.{nd}f}" for v in vals)


def header(counts: list[int]) -> str:
    return (" & L0 & L1 & L2 & L3 & L4 & L5 & all \\\\\n $n$ & " + " & ".join(str(c) for c in counts) + " \\\\\n\\midrule\n")


def counts_of(groups: dict[int, list[str]]) -> list[int]:
    c = [len(groups.get(v, [])) for v in LEVELS]
    return c + [sum(c)]


def bpb_table(seed: str, source: str, rows: dict[str, str], english: str | None = None) -> tuple[str, dict]:
    """Bits/byte table; `rows` maps label to a seed-less model prefix (e.g. 'bpe.decoder')."""
    data = {lab: bpb_file(f"{m}.{seed}" if "abl" not in m else m, source, english) for lab, m in rows.items()}
    data = {k: v for k, v in data.items() if v}
    langs = set.intersection(*[set(v) for v in data.values()])
    groups = group_by_level(langs)
    vals = {lab: {l: e["bits_per_byte"] for l, e in d.items()} for lab, d in data.items()}
    lines = [header(counts_of(groups))]
    means = {lab: level_means(v, groups) for lab, v in vals.items()}
    for lab, m in means.items():
        lines.append(f"{lab} & {fmt(m)} \\\\\n")
    lines.append("\\midrule\n\\multicolumn{8}{l}{\\emph{Ratio FANTA / BPE (of the means above)}} \\\\\n")
    for lab, m in means.items():
        if lab.startswith("FANTA"):
            ref = "BPE $\\times2$" if "$\\times2$" in lab and "BPE $\\times2$" in means else "BPE"
            lines.append(f"{lab} & {fmt([a / b for a, b in zip(m, means[ref])], 3)} \\\\\n")
    return "".join(lines), {"vals": vals, "groups": groups, "means": means}


def token_table(seed: str, source: str, fanta: str, bpe: str, english: str | None = None) -> tuple[str, dict]:
    f, b = bpb_file(f"{fanta}.{seed}", source, english), bpb_file(f"{bpe}.{seed}", source, english)
    langs = set(f) & set(b)
    groups = group_by_level(langs)
    bpt_b = {l: b[l]["bytes"] / b[l]["targets"] for l in langs}
    bpt_f = {l: f[l]["bytes"] / f[l]["targets"] for l in langs}
    share = {l: bpt_b[l] / bpt_f[l] for l in langs}  # FANTA tokens / BPE tokens for the same bytes
    bits_b = {l: b[l]["bits_per_byte"] * bpt_b[l] for l in langs}
    bits_f = {l: f[l]["bits_per_byte"] * bpt_f[l] for l in langs}
    ratio = {l: f[l]["bits_per_byte"] / b[l]["bits_per_byte"] for l in langs}
    cols = [level_means(x, groups) for x in (bpt_b, bpt_f, share, bits_b, bits_f, ratio)]
    n = counts_of(groups)
    out = []
    for i, name in enumerate([*(f"L{v}" for v in LEVELS), "all"]):
        out.append(f"{name} & {n[i]} & " + " & ".join(f"{c[i]:.2f}" if j < 5 else f"{c[i]:.3f}" for j, c in enumerate(cols)) + " \\\\\n")
    stats = {"share": share, "ratio": ratio, "oov": {l: f[l]["oov_span_bytes"] / f[l]["bytes"] for l in langs if "oov_span_bytes" in f[l]}}
    return "".join(out), stats


def sib_table(seeds: list[str], fanta_models: dict[str, str], bpe_model: str, loader, protocols: dict[str, str]) -> str:  # type: ignore[no-untyped-def]
    """SIB-200 table; `loader(model_with_seed, protocol_key)` returns {lang: acc}."""
    rows = []
    for plab, pkey in protocols.items():
        series = {"BPE": bpe_model, **fanta_models}
        data = {}
        for lab, m in series.items():
            per = [d for s in seeds if (d := loader(f"{m}.{s}", pkey)) is not None]
            if per:
                data[lab] = seed_mean(per)
        langs = set.intersection(*[set(v) for v in data.values()])
        groups = group_by_level(langs)
        means = {lab: level_means(v, groups) for lab, v in data.items()}
        rows.append((plab, counts_of(groups), means))
    out = []
    for i, (plab, n, means) in enumerate(rows):
        if i == 0:
            out.append(header(n).replace(" & L0", " &  & L0", 1).replace("$n$ &", "& $n$ &"))
        else:
            out.append("\\midrule\n")
        first = True
        for lab, m in means.items():
            out.append(f"{'\\multirow{' + str(len(means) + 1) + '}{*}{' + plab + '}' if first else ''} & {lab} & {fmt(m)} \\\\\n")
            first = False
        for lab, m in means.items():
            if lab != "BPE":
                out.append(f" & ratio ({lab}) & {fmt([a / b for a, b in zip(m, means['BPE'])], 2)} \\\\\n")
    return "".join(out)


def text_numbers(seed: str, source: str, stats: dict, groups: dict[int, list[str]]) -> str:
    ratio, share, oov = stats["ratio"], stats["share"], stats["oov"]
    langs = sorted(ratio)
    lines = [f"\n% numbers for the text ({seed}, {source}, {len(langs)} languages)"]
    top = sorted(langs, key=lambda l: -ratio[l])[:6]
    bot = sorted(langs, key=lambda l: ratio[l])[:6]
    lines.append("% largest bpb ratios:  " + ", ".join(f"{l} {ratio[l]:.2f} (L{level_of(l)})" for l in top))
    lines.append("% smallest bpb ratios: " + ", ".join(f"{l} {ratio[l]:.2f} (L{level_of(l)})" for l in bot))
    if oov:
        common = [l for l in langs if l in oov]
        lines.append(f"% Spearman(ratio, OOV byte share) = {metrics.spearman([ratio[l] for l in common], [oov[l] for l in common]):.2f}")
    lines.append(f"% Spearman(ratio, token share)    = {metrics.spearman([ratio[l] for l in langs], [share[l] for l in langs]):.2f}")
    bys = sorted(langs, key=lambda l: share[l])
    lines.append("% largest token savings:  " + ", ".join(f"{l} {share[l]:.2f}" for l in bys[:6]))
    lines.append("% smallest token savings: " + ", ".join(f"{l} {share[l]:.2f}" for l in bys[-6:]))
    lines.append("% languages without a Joshi level: " + (", ".join(l for l in langs if level_of(l) is None) or "none"))
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="LaTeX tables of language model quality by resource level.")
    p.add_argument("--out", default="output/tables/resource_level.tex")
    args = p.parse_args()
    en = ENGLISH_SOURCE or None

    rows = {"BPE": DEFAULT_BPE, "FANTA $a=0.2$": DEFAULT_FANTA, "FANTA $a=0.5$": "m5_a0.5.decoder",
            "BPE $\\times2$": "bpe.decoder_abl_lr_x2.s0", "FANTA $a=0.2$, $\\times2$": "m5_a0.2.decoder_abl_lr_x2.s0"}
    parts = []
    bpb_tex, info = bpb_table(SEED, SOURCE, rows, en)
    parts.append(f"% bits/byte by level ({SOURCE}, {SEED})\n{bpb_tex}")
    for s in SIB_SEEDS:  # robustness: ratio of level means per seed
        t, _ = bpb_table(s, SOURCE, {"BPE": DEFAULT_BPE, "FANTA $a=0.2$": DEFAULT_FANTA}, en)
        parts.append(f"% ratio check, {s}: " + t.splitlines()[-1].replace("\\\\", "").strip())
    tok_tex, stats = token_table(SEED, SOURCE, DEFAULT_FANTA, DEFAULT_BPE, en)
    parts.append(f"\n% token usage by level ({SOURCE}, {SEED}): level & n & bytes/tok BPE & FANTA & share & bits/tok BPE & FANTA & mean bpb ratio\n{tok_tex}")
    sib_dec = {"FANTA $a=0.2$": "m5_a0.2.encoder", "FANTA $a=0.5$": "m5_a0.5.encoder"}
    parts.append("\n% SIB-200 encoder by level, mean over seeds\n" + sib_table(SIB_SEEDS, sib_dec, "bpe.encoder", sib_encoder, {"In-language": "in-language", "Zero-shot": "zero-shot"}))
    parts.append(text_numbers(SEED, SOURCE, stats, info["groups"]))
    text = "\n".join(parts)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
