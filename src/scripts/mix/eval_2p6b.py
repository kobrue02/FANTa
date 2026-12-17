"""Emit and combine the sbatch evals of the 2.6B runs on the equal-text mix (BPE vs FANTA)."""

import argparse
import json
import math
import os
import shlex

import numpy as np

from common.eval import metrics
from scripts import constants

# fineweb2_test: languages whose FineWeb-2 train split the training corpus used up, so their legacy held-out is empty;
# they are held out from FineWeb-2's test split instead (FINEWEB2_SPLIT=test, no skipped documents)
SOURCES = ("fineweb2", "fineweb_edu_en", "fineweb2_test")
BPE_TOKENIZER = "tokenizers/bpe_128k.json"
FANTA_TOKENIZER = constants.FINAL_FANTA_TOKENIZER
FANTA_VOCAB = constants.FINAL_FANTA_VOCAB
SIB_INCLUDE = "src/systems/pretraining/lm_eval_tasks/sib200"
# (job tag, lm-eval tasks, few-shot, extra flags): the stage-2 suite of configs/experiments/aligned_v3.yml
LM_JOBS = (
    ("blimp", "blimp", 8, ()),
    ("xcopa", "xcopa", 8, ()),
    ("xnli", "xnli", 8, ()),
    ("xstorycloze", "xstorycloze", 8, ()),  # cloze tasks that can beat chance at 2.6B; lambada stays off (adapter audit)
    ("global_piqa", "global_piqa_nonparallel_cloze", 8, ()),
    ("sib_zero_shot", "sib200", 0, ("--include-path", SIB_INCLUDE)),
    ("sib_in_language", "sib200", 8, ("--include-path", SIB_INCLUDE)),
    ("multiblimp", "multiblimp", 0, ()),  # minimal pairs in 101 languages, scored by sentence log-probability (tokenizer-independent)
    ("mhellaswag", "hellaswag_multilingual", 8, ()),  # okapi HellaSwag translations in 30 languages (acc_norm is the metric)
)

LIMIT = 1000  # examples per lm-eval task: covers BLiMP, XCOPA (500) and SIB-200 (204) fully
BPB_BATCH = 4
PARTITION = "gpu_h100_il"
TIME = "12:00:00"


def paths(model: str, work: str) -> dict[str, object]:
    """Locations of the held-out sets, training shards and tokenizer of `model` (legacy layout)."""
    if model == "bpe":
        return {"tokenizer": os.path.join(work, BPE_TOKENIZER), "shard_dir": None, "vocab": None,
                "heldout": {s: f"{work}/heldout/mix2p6b_bpe_{s}" for s in SOURCES}}
    return {"tokenizer": FANTA_TOKENIZER, "vocab": FANTA_VOCAB, "shard_dir": f"{work}/pretrain_data/mix_small_fanta_m5_a0.2/final",
            "heldout": {s: f"{work}/heldout/mix2p6b_fanta_{s}" for s in SOURCES}}


def bpb_command(checkpoint: str, shard_dir: str, out: str, run_name: str, batch_size: int) -> list[str]:
    return ["python3", "-m", "scripts.analysis.eval_bits_per_byte_by_language", "--checkpoint", checkpoint, "--shard-dir", shard_dir,
            "--batch-size", str(batch_size), "--json-out", out, "--run-name", run_name, "--wandb-project", "pretraining", "--device", "cuda"]


def lm_command(model: str, p: dict[str, object], checkpoint: str, tasks: str, fewshot: int, limit: int, label: str, out: str,
               extra: tuple[str, ...]) -> list[str]:
    module = "systems.pretraining.cli_lm_eval" if model == "bpe" else "systems.pretraining.oov.cli_lm_eval"
    argv = ["python3", "-m", module, "--device", "cuda", "--checkpoint", checkpoint, "--tokenizer-checkpoint", str(p["tokenizer"]),
            "--tasks", tasks, "--num-fewshot", str(fewshot), "--limit", str(limit), "--label", label, "--output", out,
            "--use-wandb", "--wandb-project", "pretraining", "--run-name", label]
    argv += ["--system", "bpe"] if model == "bpe" else ["--system", "fanta", "--shard-dir", str(p["shard_dir"]), "--vocab-json", str(p["vocab"])]
    return argv + list(extra)


def build_jobs(model: str, checkpoint: str, tag: str, work: str, out_dir: str, limit: int, bpb_batch: int,
               only: tuple[str, ...] | None = None) -> list[tuple[str, list[str], str]]:
    """Return [(job name, argv, result path)] of a checkpoint's evals, restricted to the groups in `only` if given."""
    p = paths(model, work)
    jobs = []
    for s in SOURCES if only is None or "bpb" in only else ():
        name = f"{model}_{tag}_bpb_{s}"
        out = f"{out_dir}/{name}.json"
        jobs.append((name, bpb_command(checkpoint, str(p["heldout"][s]), out, name, bpb_batch), out))  # type: ignore[index]
    for kind, tasks, shots, extra in LM_JOBS:
        if only is not None and kind not in only:
            continue
        name = f"{model}_{tag}_lm_{kind}"
        out = f"{out_dir}/{name}.json"
        jobs.append((name, lm_command(model, p, checkpoint, tasks, shots, limit, name, out, extra), out))
    return jobs


def sbatch_line(script: str, name: str, partition: str, time: str, out_dir: str) -> str:
    return (f"sbatch --partition={partition} --gres=gpu:1 --cpus-per-task=8 --time={time} --job-name={name} "
            f"--output={out_dir}/logs/{name}_%j.out --error={out_dir}/logs/{name}_%j.err jobs/experiments/run.sh {script}")


def combine(results: list[dict]) -> dict:
    """Union the per-language results of disjoint held-out sets of one model and add pooled, mean and Gini."""
    langs: dict[str, dict[str, float]] = {}
    for r in results:
        dup = set(langs) & set(r["languages"])
        if dup:
            raise ValueError(f"languages in more than one held-out set: {sorted(dup)}")
        langs.update(r["languages"])
    bpbs = [v["bits_per_byte"] for v in langs.values()]
    nats, nbytes = sum(v["nats"] for v in langs.values()), sum(v["bytes"] for v in langs.values())
    return {"languages": langs, "pooled_bits_per_byte": nats / math.log(2) / nbytes, "mean_bits_per_byte": float(np.mean(bpbs)),
            "max_over_min": max(bpbs) / min(bpbs), "gini": metrics.gini_coefficient(bpbs), "lossy": any(r.get("lossy") for r in results)}


def main() -> None:
    p = argparse.ArgumentParser(description="Evals of the 2.6B runs as independent sbatch jobs.")
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("emit", help="Write the eval scripts and sbatch lines of one checkpoint.")
    e.add_argument("--model", choices=["bpe", "fanta"], required=True)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--tag", required=True, help="Checkpoint name used in files, jobs and runs.")
    e.add_argument("--work", default=os.environ.get("B"), help="Scratch workspace (default: $B).")
    e.add_argument("--out-sh", required=True)
    c = sub.add_parser("combine", help="Merge the bits/byte results of one model.")
    c.add_argument("--out", required=True)
    c.add_argument("results", nargs="+")
    args = p.parse_args()
    if args.action == "combine":
        merged = combine([json.load(open(f)) for f in args.results])
        with open(args.out, "w") as f:
            json.dump(merged, f, indent=1)
        print(f"{len(merged['languages'])} languages | pooled {merged['pooled_bits_per_byte']:.4f} | mean {merged['mean_bits_per_byte']:.4f} | "
              f"worst/best {merged['max_over_min']:.2f}x | gini {merged['gini']:.4f} -> {args.out}")
        return
    if not args.work:
        raise SystemExit("--work (or $B) is needed")
    out_dir = os.path.join(args.work, "eval_2p6b")
    os.makedirs(f"{out_dir}/scripts", exist_ok=True)
    os.makedirs(f"{out_dir}/logs", exist_ok=True)
    lines = []
    for name, argv, _ in build_jobs(args.model, args.checkpoint, args.tag, args.work, out_dir, LIMIT, BPB_BATCH):
        script = f"{out_dir}/scripts/{name}.sh"
        with open(script, "w") as f:
            f.write("#!/bin/bash\nset -e\n" + " ".join(shlex.quote(a) for a in argv) + "\n")
        lines.append(sbatch_line(script, name, PARTITION, TIME, out_dir))
    with open(args.out_sh, "w") as f:
        f.write("#!/bin/bash\n# generated by scripts.mix.eval_2p6b emit: one sbatch per eval (independent jobs)\n")
        f.writelines(line + "\n" for line in lines)
    print(f"{len(lines)} jobs -> {args.out_sh}; results in {out_dir}; after the bpb jobs finished:\n  "
          f"PYTHONPATH=src python -m scripts.mix.eval_2p6b combine --out {out_dir}/{args.model}_{args.tag}_bpb.json "
          + " ".join(f"{out_dir}/{args.model}_{args.tag}_bpb_{s}.json" for s in SOURCES))


if __name__ == "__main__":
    main()
