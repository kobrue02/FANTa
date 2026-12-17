"""Write the tabular bodies and quoted numbers for the resource-level results and the nosplit ablation."""

import argparse
import os

import numpy as np

from scripts.analysis import resource_level_tables as rlt
from scripts.analysis.nosplit_vs_fanta_by_level import bpb as load_bpb
from scripts.analysis.resource_level_downstream import ROOT, level_of, load_json, sib_encoder

FOCUS = (("zh", "Chinese (zh)"), ("wuu", "Wu (wuu)"), ("ja", "Japanese (ja)"), ("ko", "Korean (ko)"), ("th", "Thai (th)"), ("km", "Khmer (km)"))
RULES = ("\\toprule", "\\midrule", "\\bottomrule")

OUT_DIR = "output/figures/resource_level_tables"
SEED = "s0"
SOURCE = "fineweb2"
ENGLISH_SOURCE = "fineweb_edu_en"
NOSPLIT_PREFIX = "results/nosplit_mid_decoder"
DEFAULT_FANTA = "m5_a0.2.decoder"
DEFAULT_BPE = "bpe.decoder"


def tabular(spec: str, header: str, rows: str) -> str:
    """Build a tabular; `header` is the newline-terminated lines before the first midrule."""
    return f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header}{rows}\\bottomrule\n\\end{{tabular}}\n"


def split_header(block: str) -> tuple[str, str]:
    head, rest = block.split("\\midrule\n", 1)
    return head, "\\midrule\n" + rest


def nosplit_body(sources: dict[str, tuple[dict, dict, dict]]) -> tuple[str, dict]:
    """Table of nosplit minus original; `sources` maps name to (nosplit, original, bpe) bits/byte per language."""
    fw, wk = sources["fineweb2"], sources["wikipedia"]

    def common(src):  # type: ignore[no-untyped-def]
        return sorted(set(src[0]) & set(src[1]) & set(src[2]))

    def agg(src, langs):  # type: ignore[no-untyped-def]
        n, o, b = src
        return [float(np.mean([d[l] for l in langs])) for d in (b, o, n)] + [float(np.mean([n[l] - o[l] for l in langs]))]

    def d(v: float) -> str:
        return f"$-${abs(v):.3f}" if v < 0 else f"+{v:.3f}"

    rows = []
    for key, label in FOCUS:
        b, o, n, dl = agg(fw, [key]) if key in common(fw) else [float("nan")] * 4
        dw = agg(wk, [key])[3] if key in common(wk) else float("nan")
        rows.append(f"{label} & {b:.3f} & {o:.3f} & {n:.3f} & {d(dl)} & {d(dw)} \\\\\n")
    rows.append("\\midrule\n")
    cf, cw = common(fw), common(wk)
    groups = {"Level 5 mean": (lambda l: level_of(l) == 5), "Levels 0--4 mean": (lambda l: level_of(l) in range(5)), "All languages": (lambda l: True)}
    stats = {}
    for name, sel in groups.items():
        lf, lw = [l for l in cf if sel(l)], [l for l in cw if sel(l)]
        b, o, n, dl = agg(fw, lf)
        dw = agg(wk, lw)[3]
        ns = f"{len(lf)}" if len(lf) == len(lw) else f"{len(lf)}/{len(lw)}"
        rows.append(f"{name} ($n{{=}}{ns}$) & {b:.3f} & {o:.3f} & {n:.3f} & {d(dl)} & {d(dw)} \\\\\n")
        stats[name] = {"fineweb2": [b, o, n, dl], "wikipedia_delta": dw, "n": (len(lf), len(lw))}
    head = ("\\multicolumn{1}{c}{} & \\multicolumn{4}{c}{FineWeb-2} & Wikipedia \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-6}\n"
            " & BPE & original & nosplit & $\\Delta$ & $\\Delta$ \\\\\n")
    return tabular("l rrrr r", head, "\\midrule\n" + "".join(rows)), stats


def seed_spread(langs: list[str], source: str, model: str) -> dict[str, float]:
    a, b = (load_bpb(f"{ROOT}/bpb/{model}.{s}_{source}.json") for s in ("s0", "s1"))
    return {l: abs(a[l] - b[l]) for l in langs if a and b and l in a and l in b}


MODELS = (("BPE (128k)", "bpe"), ("FANTA, $a=0.2$", "m5_a0.2"), ("FANTA, $a=0.5$", "m5_a0.5"))


def overview_values(seeds: list[str]) -> dict[str, dict[str, list[float]]]:
    """Per model and metric, one value per seed."""
    out: dict[str, dict[str, list[float]]] = {}
    for _, m in MODELS:
        vals: dict[str, list[float]] = {"bpb": [], "blimp": [], "sib_in": [], "sib_zero": []}
        for s in seeds:
            vals["bpb"].append(load_json(f"{ROOT}/bpb/{m}.decoder.{s}_fineweb2.json")["pooled_bits_per_byte"])
            res = load_json(f"{ROOT}/lmeval/{m}.decoder.{s}_tasks.json")["results"]
            vals["blimp"].append(float(np.mean([v["acc,none"] for k, v in res.items() if k.startswith("blimp_") and "acc,none" in v])))
            for key, proto in (("sib_in", "in-language"), ("sib_zero", "zero-shot")):
                vals[key].append(float(np.mean(list((sib_encoder(f"{m}.encoder.{s}", proto) or {}).values()))))
        out[m] = vals
    return out


def overview_body(values: dict[str, dict[str, list[float]]]) -> str:
    rows = "".join(f"{label} & " + " & ".join(f"{np.mean(values[m][k]):.3f}" for k in ("bpb", "blimp", "sib_in", "sib_zero")) + " \\\\\n"
                   for label, m in MODELS)
    return tabular("lcccc", " & bits/byte & BLiMP & SIB in-lang. & SIB zero-shot \\\\\n", "\\midrule\n" + rows)


def budget_body(budget: dict, bpb: dict[str, float], seed: str = "s0") -> str:
    """Steps, planned tokens, wall time and GPU-hours of the seed's runs, from the W&B snapshot."""
    rows = []
    for label, m in MODELS:
        b = budget[f"{m}.decoder.{seed}"]
        steps = f"{b['total_steps']:,}".replace(",", "{,}")
        rows.append(f"{label} & {steps} & {b['planned_training_tokens'] / 1e9:.2f}\\,B & {b['elapsed_h']:.1f}\\,h & {b['gpu_h']:.0f} & "
                    f"{bpb[m]:.3f} \\\\\n")
    return tabular("lrrrrr", " & steps & trunk tokens & wall time & GPU-h & bits/byte \\\\\n", "\\midrule\n" + "".join(rows))


def main() -> None:
    p = argparse.ArgumentParser(description="LaTeX tabular bodies for the resource-level results.")
    p.parse_args()
    en = ENGLISH_SOURCE or None
    os.makedirs(OUT_DIR, exist_ok=True)
    written, numbers = [], []

    def write(name: str, tex: str) -> None:
        path = os.path.join(OUT_DIR, f"fig_{name}_body.tex")
        assert tex.count("{") == tex.count("}") and tex.count("\\begin{tabular}") == tex.count("\\end{tabular}") == 1, name
        with open(path, "w", encoding="utf-8") as f:
            f.write(tex)
        written.append(path)

    rows = {"BPE": DEFAULT_BPE, "FANTA $a=0.2$": DEFAULT_FANTA, "FANTA $a=0.5$": "m5_a0.5.decoder",
            "BPE $\\times2$": "bpe.decoder_abl_lr_x2.s0", "FANTA $a=0.2$, $\\times2$": "m5_a0.2.decoder_abl_lr_x2.s0"}
    block, info = rlt.bpb_table(SEED, SOURCE, rows, en)
    head, body = split_header(block)
    write("bpb_by_level", tabular("lrrrrrrr", head, body))

    tok_block, stats = rlt.token_table(SEED, SOURCE, DEFAULT_FANTA, DEFAULT_BPE, en)
    tok_head = (" & $n$ & \\multicolumn{2}{c}{bytes/token} & share & \\multicolumn{2}{c}{bits/token} & bpb ratio \\\\\n"
                " &  & BPE & FANTA & & BPE & FANTA & F/B \\\\\n\\midrule\n")
    write("token_usage", tabular("lrrrrrrr", tok_head, tok_block))

    seeds = ["s0", "s1"]
    sib = rlt.sib_table(seeds, {"FANTA $a=0.2$": "m5_a0.2.encoder", "FANTA $a=0.5$": "m5_a0.5.encoder"}, "bpe.encoder", sib_encoder,
                        {"In-language": "in-language", "Zero-shot": "zero-shot"})
    head, body = split_header(sib)
    write("sib_by_level", tabular("llrrrrrrr", head, body))

    src = {}
    for s in ("fineweb2", "wikipedia"):
        new, old, bpe = (load_bpb(f) for f in (f"{NOSPLIT_PREFIX}_{s}.json", f"{ROOT}/bpb/{DEFAULT_FANTA}.{SEED}_{s}.json",
                                                f"{ROOT}/bpb/{DEFAULT_BPE}.{SEED}_{s}.json"))
        if not (new and old and bpe):
            raise SystemExit(f"missing nosplit/old/bpe bits/byte file for {s}")
        src[s] = (new, old, bpe)
    ns_tex, ns_stats = nosplit_body(src)
    write("nosplit_ablation", ns_tex)

    ov = overview_values(["s0", "s1"])
    write("overview", overview_body(ov))
    numbers.append("% overview per seed (s0, s1): " + "; ".join(f"{m} " + ", ".join(f"{k} {[round(x, 3) for x in v]}" for k, v in d.items()) for m, d in ov.items()))
    budget_file = f"{ROOT}/training_budget.json"
    budget = load_json(budget_file)
    if budget is None:
        print(f"no {budget_file}: run scripts.analysis.fetch_training_budget (needs W&B access); budget table skipped")
    else:
        write("budget", budget_body(budget, {m: ov[m]["bpb"][0] for _, m in MODELS}))
    numbers.append(rlt.text_numbers(SEED, SOURCE, stats, info["groups"]))
    spread = seed_spread([k for k, _ in FOCUS], "fineweb2", DEFAULT_FANTA)
    numbers.append("% original-FANTA seed spread |s0-s1| (fineweb2): " + ", ".join(f"{l} {v:.3f}" for l, v in spread.items()))
    numbers.append(f"% nosplit aggregates: {ns_stats}")
    num_path = os.path.join(OUT_DIR, "resource_level_numbers.txt")
    with open(num_path, "w", encoding="utf-8") as f:
        f.write("\n".join(numbers) + "\n")
    print("wrote:\n  " + "\n  ".join([*written, num_path]))


if __name__ == "__main__":
    main()
