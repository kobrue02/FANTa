"""Emit the language-model evals of the robustness package for a BPE and FANTA model pair."""

import argparse
import os
import shlex
from scripts import constants

# held-out sets that together cover the 107 languages of the mix (2.6B has three, see eval_2p6b.SOURCES)
SETS = {"mid": ("fineweb2", "fineweb_edu_en"), "2p6b": ("fineweb2", "fineweb_edu_en", "fineweb2_test")}


def config(scale: str, work: str, bpe_ckpt: str | None, fanta_ckpt: str | None) -> dict[str, dict]:
    if scale == "mid":
        av3 = "checkpoints/exp/aligned_v3"
        return {"bpe": {"ckpt": f"{av3}/models/bpe.decoder.s0/final.pt", "tokenizer": f"{av3}/seg/bpe_128k_s0.json", "vocab": None,
                        "heldout": {s: f"{work}/exp/aligned_v3/heldout/bpe_{s}" for s in SETS[scale]}},
                "fanta": {"ckpt": f"{av3}/models/m5_a0.2.decoder.s0/final.pt", "tokenizer": f"{av3}/seg/m5_a0.2_s0.pt",
                          "vocab": constants.FINAL_FANTA_VOCAB,
                          "heldout": {s: f"{work}/exp/aligned_v3/heldout/m5_a0.2_{s}" for s in SETS[scale]}}}
    from scripts.mix import eval_2p6b

    if not (bpe_ckpt and fanta_ckpt):
        raise SystemExit("scale 2p6b needs --bpe-ckpt and --fanta-ckpt")
    out = {}
    for model, ckpt in (("bpe", bpe_ckpt), ("fanta", fanta_ckpt)):
        p = eval_2p6b.paths(model, work)
        out[model] = {"ckpt": ckpt, "tokenizer": p["tokenizer"], "vocab": p["vocab"], "heldout": p["heldout"]}
    return out


def jobs(scale: str, cfg: dict[str, dict], out_dir: str) -> list[tuple[str, list[str], str, str]]:
    """Return [(name, argv, partition/time flags, result path)]."""
    res = "--partition=gpu_h100_il --gres=gpu:1 --cpus-per-task=8"
    hours = "12:00:00" if scale == "mid" else "36:00:00"  # the 2.6B model is about nine times the mid-size one; a timed-out collect writes nothing
    py = ["python3", "-m"]
    items = []
    for model, c in cfg.items():
        for s, shard in c["heldout"].items():
            out = f"{out_dir}/{model}_windows_{s}.json"
            argv = py + ["scripts.robustness.bpb_bootstrap", "collect", "--model", model, "--checkpoint", c["ckpt"], "--shard-dir", shard,
                         "--tokenizer", c["tokenizer"], "--json-out", out] + (["--vocab-json", c["vocab"]] if c["vocab"] else [])
            items.append((f"rob_{scale}_{model}_win_{s}", argv, f"{res} --time={hours}", out))
        first, *rest = c["heldout"].values()
        out = f"{out_dir}/{model}_flores.json"
        argv = py + ["scripts.robustness.flores_bits", "collect", "--model", model, "--checkpoint", c["ckpt"], "--tokenizer", c["tokenizer"],
                     "--shard-dir", first, "--lang-shard-dirs", *rest, "--json-out", out] + (["--vocab-json", c["vocab"]] if c["vocab"] else [])
        items.append((f"rob_{scale}_{model}_flores", argv, f"{res} --time={hours}", out))
    f = cfg["fanta"]
    out = f"{out_dir}/accounting_fanta.json"
    items.append((f"rob_{scale}_account_fanta", py + ["scripts.robustness.span_accounting", "--system", "fanta", "--checkpoint", f["tokenizer"], "--vocab-json", f["vocab"],
                                                      "--out", out], "--partition=gpu_a100_il --gres=gpu:1 --cpus-per-task=8 --time=06:00:00", out))
    out = f"{out_dir}/accounting_word.json"
    items.append((f"rob_{scale}_account_word", py + ["scripts.robustness.span_accounting", "--system", "word", "--out", out],
                  "--partition=cpu_il --gres=none --cpus-per-task=8 --mem=96G --time=12:00:00", out))
    return items


def analyze_script(scale: str, cfg: dict[str, dict], out_dir: str, res_dir: str) -> str:
    sets = list(cfg["bpe"]["heldout"])
    lines = ["#!/bin/bash", "# CPU steps after the collect jobs of scale " + scale, "set -euo pipefail", f"mkdir -p {res_dir}"]
    if scale == "mid":  # combined bpb files of the mid-size pair (the 2.6B ones come from eval_2p6b combine)
        for model, name in (("bpe", "bpe.decoder.s0"), ("fanta", "m5_a0.2.decoder.s0")):
            files = " ".join(f"output/results/exp/aligned_v3/bpb/{name}_{s}.json" for s in sets)
            lines.append(f"python3 -m scripts.mix.eval_2p6b combine --out {out_dir}/{model}_bpb.json {files}")
    else:  # combined files of the final evaluation (eval_2p6b combine, tag final)
        work = os.path.dirname(os.path.dirname(out_dir))
        lines += [f"cp {work}/eval_2p6b/{model}_final_bpb.json {out_dir}/{model}_bpb.json" for model in ("bpe", "fanta")]
    wins = lambda m: " ".join(f"{out_dir}/{m}_windows_{s}.json" for s in sets)  # noqa: E731
    lines += [f"python3 -m scripts.robustness.bpb_bootstrap analyze --bpe {wins('bpe')} --fanta {wins('fanta')} --fanta-bpb {out_dir}/fanta_bpb.json --out {res_dir}/bpb_bootstrap.json",
              f"python3 -m scripts.robustness.flores_bits analyze --bpe {out_dir}/bpe_flores.json --fanta {out_dir}/fanta_flores.json --out {res_dir}/flores_bits.json",
              f"python3 -m scripts.robustness.gap_decomposition --fanta {out_dir}/fanta_bpb.json --bpe {out_dir}/bpe_bpb.json --out {res_dir}/gap_decomposition.json"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Emit the language model evals of the robustness package.")
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--scale", choices=["mid", "2p6b"], required=True)
    e.add_argument("--work", default=os.environ.get("B"))
    e.add_argument("--bpe-ckpt")
    e.add_argument("--fanta-ckpt")
    e.add_argument("--out-sh", required=True)
    args = p.parse_args()
    if not args.work:
        raise SystemExit("--work (or $B) is needed")
    out_dir = f"{args.work}/robustness/{args.scale}"
    res_dir = f"output/results/robustness/{args.scale}"
    cfg = config(args.scale, args.work, args.bpe_ckpt, args.fanta_ckpt)
    os.makedirs(f"{out_dir}/scripts", exist_ok=True)
    os.makedirs(f"{out_dir}/logs", exist_ok=True)
    lines = ["#!/bin/bash", f"# generated by scripts.robustness.lm_evals emit --scale {args.scale}: independent jobs, submit from the repo root"]
    for name, argv, flags, _ in jobs(args.scale, cfg, out_dir):
        script = f"{out_dir}/scripts/{name}.sh"
        with open(script, "w", encoding="utf-8") as f:
            f.write("#!/bin/bash\nset -e\n" + " ".join(shlex.quote(a) for a in argv) + "\n")
        lines.append(f"sbatch {flags} --job-name={name} --output={out_dir}/logs/{name}_%j.out --error={out_dir}/logs/{name}_%j.err jobs/experiments/run.sh {script}")
    os.makedirs(os.path.dirname(args.out_sh) or ".", exist_ok=True)
    with open(args.out_sh, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    ana = os.path.join(os.path.dirname(args.out_sh) or ".", f"analyze_{args.scale}.sh")
    with open(ana, "w", encoding="utf-8") as f:
        f.write(analyze_script(args.scale, cfg, out_dir, res_dir))
    print(f"{len(lines) - 2} jobs -> {args.out_sh}; after they finished: bash {ana}")


if __name__ == "__main__":
    main()
