"""Emit and summarize the tokenizer-level robustness runs of the final FANTA design."""

import argparse
import glob
import json
import os
import shlex
import statistics

import numpy as np
import yaml

from common.eval import metrics

BASE_DIR = "output/experiments/aligned_v3/run/configs"
RUN_DIR = "output/robustness/run"
CKPT_DIR = "checkpoints/robustness"
VOCAB_DIR = "vocab_out/robustness"
RESULT_DIR = "output/results/robustness/tok_eval"
AV3_RESULTS = "output/results/exp/aligned_v3/tok_eval"
SPEC = "configs/data/mix_mid.yml"
SPEC_CACHE = "${B}/exp/aligned_v1/spec_cache"
HARVEST_CACHE = "${B}/harvest_cache"
EVAL_PARTS = "bouquet_test,flores_devtest,mix_heldout"
MORPH = ("--morphology-gold-dir data/morphology_gold_ext_plus --morphology-protocol heldout --morphscore "
         "--morphscore-gold-dir data/morphology_gold_ext_plus --morphscore-protocol heldout --morphscore-sources morphscore_ud")

FINAL_CELL, CONTROL_CELL = "m5_a0.2", "m0_a0.2"
SEEDS = {FINAL_CELL: (2, 3, 4, 5), CONTROL_CELL: (2, 3)}  # seeds 0 and 1 already exist (aligned_v3 tok_eval)
ABLATION_SEEDS = (0, 1)
ABLATIONS = {"anchor_only": {"lambda_fair": 0.0}, "gini_only": {"lambda_rate": 0.0}, "neither": {"lambda_fair": 0.0, "lambda_rate": 0.0}}
BPE_PARALLEL_REPEATS = (1, 10)
KINDS = ("seeds", "ablation", "bpe_parallel")



def seg_runs(kind: str) -> list[dict]:
    """Return [{tag, cell, seed, overrides}] for `kind` (seeds or ablation)."""
    if kind == "seeds":
        return [{"tag": f"{cell}_s{s}", "cell": cell, "seed": s, "overrides": {}} for cell, seeds in SEEDS.items() for s in seeds]
    return [{"tag": f"{FINAL_CELL}_{name}_s{s}", "cell": FINAL_CELL, "seed": s, "overrides": ov}
            for name, ov in ABLATIONS.items() for s in ABLATION_SEEDS]


def seg_config(run: dict, base_dir: str = BASE_DIR) -> dict:
    """The cell's seed-0 config with seed, output paths, run name and overrides replaced."""
    with open(os.path.join(base_dir, f"seg_{run['cell']}_s0.yml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tag = run["tag"]
    cfg.update(seed=run["seed"], output_dir=f"{CKPT_DIR}/seg/{tag}.pt", vocab_out=f"{VOCAB_DIR}/seg/{tag}_vocab.json",
               run_name=f"robustness.{tag}", **run["overrides"])
    return cfg


def train_script(run: dict, cfg_path: str) -> str:
    tag = run["tag"]
    return "\n".join([
        "#!/bin/bash", f"# robustness run {tag}: segmenter training (the manifest's command, seed {run['seed']}, overrides {run['overrides'] or 'none'})",
        "set -euo pipefail", f"mkdir -p {CKPT_DIR}/seg {VOCAB_DIR}/seg",
        f"export SPEC_CACHE_DIR=${{SPEC_CACHE_DIR:-{SPEC_CACHE}}}",
        f"python3 src/train.py fanta -c {cfg_path} --output-dir {CKPT_DIR}/seg/{tag}.pt --vocab-out {VOCAB_DIR}/seg/{tag}_vocab.json "
        f"--vocab-stats-out {VOCAB_DIR}/seg/{tag}_vocab_stats.json --run-name robustness.{tag} --use-wandb --wandb-project fanta", ""])


def eval_script(run: dict) -> str:
    tag = run["tag"]
    return "\n".join([
        "#!/bin/bash", f"# robustness run {tag}: tokenizer eval (the manifest's tok_eval command)", "set -euo pipefail", f"mkdir -p {RESULT_DIR}",
        f"export SPEC_CACHE_DIR=${{SPEC_CACHE_DIR:-{SPEC_CACHE}}}",
        f"python3 src/evaluate.py fanta --checkpoint {CKPT_DIR}/seg/{tag}.pt --eval-data-source spec --spec {SPEC} --eval-parts {EVAL_PARTS} "
        f"--vocab-size 50000 --device cuda --output {RESULT_DIR}/{tag}.json --result-key {tag} --run-name robustness.tokeval.{tag} "
        f"--use-wandb --wandb-project fanta {MORPH}", ""])


def bpe_runs() -> list[dict]:
    return [{"tag": f"bpe_parallel_x{r}", "repeat": r} for r in BPE_PARALLEL_REPEATS]


def bpe_train_script(run: dict) -> str:
    tag = run["tag"]
    return "\n".join([
        "#!/bin/bash", f"# robustness run {tag}: BPE-128k on the harvest text plus the parallel anchor set (each group x{run['repeat']})",
        "set -euo pipefail", f"mkdir -p {CKPT_DIR}/bpe {VOCAB_DIR}/bpe", f"export SPEC_CACHE_DIR=${{SPEC_CACHE_DIR:-{SPEC_CACHE}}}",
        f"python3 src/train.py bpe -c {BASE_DIR}/ref_bpe_128k_s0.yml --output-dir {CKPT_DIR}/bpe/{tag}.json --vocab-out {VOCAB_DIR}/bpe/{tag}_vocab.json "
        f"--vocab-stats-out {VOCAB_DIR}/bpe/{tag}_vocab_stats.json --run-name robustness.{tag} --use-wandb --wandb-project bpe "
        f"--data-spec {SPEC} --data-role vocab_harvest --data-cache-dir {HARVEST_CACHE} "
        f"--data-extra-role tokenizer_train_anchor --data-extra-repeat {run['repeat']}", ""])


def bpe_eval_script(run: dict) -> str:
    tag = run["tag"]
    return "\n".join([
        "#!/bin/bash", f"# robustness run {tag}: tokenizer eval", "set -euo pipefail", f"mkdir -p {RESULT_DIR}", f"export SPEC_CACHE_DIR=${{SPEC_CACHE_DIR:-{SPEC_CACHE}}}",
        f"python3 src/evaluate.py bpe --checkpoint {CKPT_DIR}/bpe/{tag}.json --eval-data-source spec --spec {SPEC} --eval-parts {EVAL_PARTS} "
        f"--vocab-size 128000 --device cpu --output {RESULT_DIR}/{tag}.json --result-key {tag} --run-name robustness.tokeval.{tag} "
        f"--use-wandb --wandb-project fanta {MORPH}", ""])


def sbatch_pair(tag: str, train: str, evaluate: str, train_res: str, eval_res: str) -> list[str]:
    """Two sbatch lines through the generic runner; the eval waits for training with afterok."""
    var = "t_" + tag.replace(".", "_").replace("-", "_")
    return [f"{var}=$(sbatch --parsable {train_res} --job-name=rob_{tag}_train --output=logs/%x_%j.out --error=logs/%x_%j.err jobs/experiments/run.sh {train})",
            f"sbatch --dependency=afterok:${var} {eval_res} --job-name=rob_{tag}_eval --output=logs/%x_%j.out --error=logs/%x_%j.err jobs/experiments/run.sh {evaluate}"]


SEG_TRAIN_RES = "--partition=gpu_a100_il --gres=gpu:1 --cpus-per-task=16 --time=06:00:00"
SEG_EVAL_RES = "--partition=gpu_a100_il --gres=gpu:1 --cpus-per-task=8 --time=06:00:00"
BPE_TRAIN_RES = "--partition=cpu_il --gres=none --cpus-per-task=32 --mem=200G --time=24:00:00"
BPE_EVAL_RES = "--partition=cpu_il --gres=none --cpus-per-task=8 --mem=64G --time=04:00:00"


def emit(kind: str, out_sh: str) -> list[str]:
    os.makedirs(f"{RUN_DIR}/configs", exist_ok=True)
    os.makedirs(f"{RUN_DIR}/jobs", exist_ok=True)
    lines = ["#!/bin/bash", f"# generated by scripts.robustness.tokenizer_runs emit --kind {kind}: train -> eval chains, submit from the repo root",
             "set -euo pipefail", "mkdir -p logs"]
    if kind == "bpe_parallel":
        for run in bpe_runs():
            paths = {k: f"{RUN_DIR}/jobs/{run['tag']}.{k}.sh" for k in ("train", "eval")}
            for k, text in (("train", bpe_train_script(run)), ("eval", bpe_eval_script(run))):
                with open(paths[k], "w", encoding="utf-8") as f:
                    f.write(text)
            lines += sbatch_pair(run["tag"], paths["train"], paths["eval"], BPE_TRAIN_RES, BPE_EVAL_RES)
    else:
        for run in seg_runs(kind):
            cfg_path = f"{RUN_DIR}/configs/seg_{run['tag']}.yml"
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write(f"# generated by scripts.robustness.tokenizer_runs for {run['tag']} from {BASE_DIR}/seg_{run['cell']}_s0.yml\n")
                yaml.safe_dump(seg_config(run), f, sort_keys=False)
            paths = {k: f"{RUN_DIR}/jobs/{run['tag']}.{k}.sh" for k in ("train", "eval")}
            for k, text in (("train", train_script(run, cfg_path)), ("eval", eval_script(run))):
                with open(paths[k], "w", encoding="utf-8") as f:
                    f.write(text)
            lines += sbatch_pair(run["tag"], paths["train"], paths["eval"], SEG_TRAIN_RES, SEG_EVAL_RES)
    with open(out_sh, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines



def parity_stats(token_parity: dict[str, float]) -> dict[str, float]:
    """Gini, max/min spread, P95/P5 and P90/P10 of token parity over languages."""
    v = np.array(sorted(token_parity.values()), dtype=float)
    return {"gini": metrics.gini_coefficient(v), "spread": float(v[-1] / v[0]), "p95_p5": float(np.percentile(v, 95) / np.percentile(v, 5)),
            "p90_p10": float(np.percentile(v, 90) / np.percentile(v, 10))}


def run_row(result: dict) -> dict[str, float]:
    """Table-row numbers of one tok_eval result; morphology columns are NaN if absent."""
    tp = result["token_parity"]
    row = {**parity_stats(tp), "compression": float(np.mean(list(result["per_lang_compression"].values()))), "n_languages": float(len(tp))}
    morph = result.get("morphology") or {}
    meds = [m["med"] for m in morph.values() if isinstance(m, dict) and "med" in m]
    f1s = [m["consistency_f1"] for m in morph.values() if isinstance(m, dict) and "consistency_f1" in m]
    row["med"] = float(np.mean(meds)) if meds else float("nan")
    row["f1"] = float(np.mean(f1s)) if f1s else float("nan")
    mix = ((result.get("eval_parts") or {}).get("mix_heldout") or {}).get("macro") or {}
    row["doc_compression"] = float(mix.get("mean_compression", float("nan")))
    return row


def load_result(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data[next(k for k in data if not k.startswith("_"))]


def canonical_keep(languages_file: str) -> set[str]:
    """Canonical language keys of a key-set file, used to restrict rows to the thesis' 259 BOUQuET languages."""
    from common.data.languages import lang_codes

    norm = lang_codes.Normalizer(None)
    with open(languages_file, encoding="utf-8") as f:
        stems = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    return {norm.key(x) or x for x in stems}


def restrict(result: dict, keep: set[str] | None) -> dict:
    """Cut the per-language parity and compression to `keep` (None: unchanged)."""
    if keep is None:
        return result
    return {**result, "token_parity": {k: v for k, v in result["token_parity"].items() if k in keep},
            "per_lang_compression": {k: v for k, v in result["per_lang_compression"].items() if k in keep}}


def collect(patterns: list[str], keep: set[str] | None = None) -> dict[str, dict[str, float]]:
    """Return {file stem: row} for every result file matching the glob patterns."""
    rows = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            rows[os.path.basename(path)[: -len(".json")]] = run_row(restrict(load_result(path), keep))
    return rows


COLUMNS = (("compression", "compr."), ("gini", "Gini"), ("spread", "max/min"), ("p95_p5", "P95/P5"), ("p90_p10", "P90/P10"), ("med", "MED"), ("f1", "F1"))


def table(rows: dict[str, dict[str, float]], groups: dict[str, list[str]]) -> str:
    """One line per run, then mean and sd, per group of tags."""
    out = [f"{'run':34s}" + "".join(f"{label:>10s}" for _, label in COLUMNS)]
    for label, tags in groups.items():
        present = [t for t in tags if t in rows]
        if not present:
            continue
        out.append(f"{label} (n={len(present)})")
        for t in present:
            out.append(f"  {t:32s}" + "".join(f"{rows[t][k]:10.3f}" for k, _ in COLUMNS))
        if len(present) > 1:
            for name, fn in (("mean", statistics.fmean), ("sd", statistics.stdev)):
                out.append(f"  {name:32s}" + "".join(f"{fn([rows[t][k] for t in present if not np.isnan(rows[t][k])] or [float('nan')] * 2):10.3f}" for k, _ in COLUMNS))
    return "\n".join(out)


def summarize(kind: str, keep: set[str] | None = None) -> tuple[str, dict]:
    pats = [f"{RESULT_DIR}/*.json"]
    if kind == "seeds":
        pats.append(f"{AV3_RESULTS}/m5_a0.2_s[01].json")
        pats.append(f"{AV3_RESULTS}/m0_a0.2_s[01].json")
        rows = collect(pats, keep)
        groups = {"final cell (lambda_morph 5, anchor 0.2)": [f"{FINAL_CELL}_s{s}" for s in range(8)],
                  "control (lambda_morph 0, anchor 0.2)": [f"{CONTROL_CELL}_s{s}" for s in range(8)]}
    elif kind == "ablation":
        pats.append(f"{AV3_RESULTS}/m5_a0.2_s[01].json")
        rows = collect(pats, keep)
        groups = {"full objective (final cell)": [f"{FINAL_CELL}_s0", f"{FINAL_CELL}_s1"],
                  **{name: [f"{FINAL_CELL}_{name}_s{s}" for s in ABLATION_SEEDS] for name in ABLATIONS}}
    else:
        rows = collect([f"{RESULT_DIR}/bpe_parallel_x*.json", f"{AV3_RESULTS}/bpe_128k_s0.json"], keep)
        groups = {"BPE-128k, harvest text only": ["bpe_128k_s0"], **{f"BPE-128k + parallel set x{r}": [f"bpe_parallel_x{r}"] for r in BPE_PARALLEL_REPEATS}}
    return table(rows, groups), rows


def main() -> None:
    p = argparse.ArgumentParser(description="Robustness runs of the final FANTA design and their summaries.")
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("emit", help="Write configs, job scripts and the submit script.")
    e.add_argument("--kind", choices=KINDS, required=True)
    s = sub.add_parser("summarize", help="Mean/sd table of the finished runs.")
    s.add_argument("--kind", choices=KINDS, required=True)
    s.add_argument("--json-out", default=None)
    s.add_argument("--languages-file", default=None, help="Keep only the language codes listed in this file.")
    args = p.parse_args()
    if args.action == "emit":
        out_sh = f"{RUN_DIR}/submit_{args.kind}.sh"
        os.makedirs(os.path.dirname(out_sh), exist_ok=True)
        lines = emit(args.kind, out_sh)
        print(f"{sum(1 for l in lines if 'sbatch' in l) // 2} chains -> {out_sh}\n  bash {shlex.quote(out_sh)}")
        return
    text, rows = summarize(args.kind, canonical_keep(args.languages_file) if args.languages_file else None)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
