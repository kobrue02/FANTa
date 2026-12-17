"""Out-of-vocabulary share against FANTA's lookup vocabulary size, computed from one cached tokenization pass."""

import argparse
import glob
import json
import os
import re
from scripts import constants

TOKEN_FREQ = "${B}/exp/aligned_v3/harvest/m5_a0.2_token_freq.pkl"
TOKENIZER_CKPT = constants.FINAL_FANTA_TOKENIZER
VOCAB_DIR = "vocab_out/exp/aligned_v3/vs"
SPANS = "output/results/exp/aligned_v3/vs/fanta_spans.pkl"
OOV_DIR = "output/results/exp/aligned_v3/vs/oov"
SIZES = (32000, 64000, 192000, 384000, 512000)
ALLOCATIONS = ("unconstrained", "equal_share")
BALANCED_SIZES = (32000, 64000, 128000, 192000, 256000, 384000, 512000)  # `balanced` is the final vocabulary's rule (the extraction default), not a grid search cell
BALANCED_DIR = "vocab_out/robustness/balanced"


def commands(sizes: tuple[int, ...] = SIZES, allocations: tuple[str, ...] = ALLOCATIONS) -> list[str]:
    s, a = ",".join(map(str, sizes)), ",".join(allocations)
    return [
        f"mkdir -p {VOCAB_DIR} {OOV_DIR}",
        f"python3 -m systems.tokenization.vocab_alloc.cli --load-token-freq {TOKEN_FREQ} --sizes {s} --allocations {a} --out-dir {VOCAB_DIR} "
        f"--fair-target tokens --spec configs/data/mix_mid.yml --segmenter-checkpoint {TOKENIZER_CKPT} --segmenter-run m5_a0.2_s0",
        f"python3 -m systems.tokenization.vocab_alloc.oov --spans {SPANS} --vocab-dir {VOCAB_DIR} --sizes {s} --allocations {a} --out-dir {OOV_DIR}"]


def balanced_commands(sizes: tuple[int, ...] = BALANCED_SIZES) -> list[str]:
    """Commands applying the extraction rule at every size in single-cell mode, since vocab_alloc has no code for `balanced`."""
    out = [f"mkdir -p {BALANCED_DIR} {OOV_DIR}"]
    for v in sizes:
        out.append(f"python3 -m systems.tokenization.vocab_alloc.cli --load-token-freq {TOKEN_FREQ} --vocab-size {v} --allocation balanced --out {BALANCED_DIR}/fanta_balanced_{v}.json "
                   f"--spec configs/data/mix_mid.yml --segmenter-checkpoint {TOKENIZER_CKPT} --segmenter-run m5_a0.2_s0")
    out.append(f"python3 -m scripts.robustness.vocab_size_oov balanced-oov --sizes {','.join(map(str, sizes))}")
    return out


def balanced_oov(sizes: tuple[int, ...], spans: str = SPANS, vocab_dir: str = BALANCED_DIR, out_dir: str = OOV_DIR) -> None:
    """OOV share of the `balanced` vocabularies, written in the format of vocab_alloc.oov so `rows` finds it."""
    import pickle

    from common.eval import mix_heldout
    from systems.tokenization.vocab_alloc import spans_cache

    with open(spans, "rb") as f:
        cache = pickle.load(f)
    os.makedirs(out_dir, exist_ok=True)
    for v in sizes:
        vocab = mix_heldout.load_vocab_bytes(os.path.join(vocab_dir, f"fanta_balanced_{v}.json"))
        res = spans_cache.oov_for_vocab(cache, vocab)
        with open(os.path.join(out_dir, f"fanta_vs{v // 1000}k_albal.json"), "w", encoding="utf-8") as f:
            json.dump({f"vs_oov_fanta_vs{v // 1000}k_albal": res, "_provenance": {"kind": "vs_fanta_oov", "allocation": "balanced", "vocab_size_requested": v, "realised_vocab_size": len(vocab)}}, f)
        macro = res["eval_parts"]["mix_heldout"]["macro"]
        print(f"balanced V={v}: held-out OOV token share {macro['mean_oov_token_share']:.3f}, byte share {macro['mean_oov_byte_share']:.3f} (realised {len(vocab)} entries)", flush=True)


def rows(oov_dir: str = OOV_DIR) -> list[dict]:
    """One row per cell: size, allocation and macro OOV shares on held-out documents and BOUQuET test."""
    out = []
    for path in sorted(glob.glob(os.path.join(oov_dir, "fanta_vs*k_al*.json"))):
        m = re.search(r"fanta_vs(\d+)k_al(\w+)\.json$", path)
        if not m:
            continue
        with open(path, encoding="utf-8") as f:
            body = json.load(f)
        cell = body[next(k for k in body if not k.startswith("_"))]
        mix = cell["eval_parts"]["mix_heldout"]["macro"]
        row = {"size": int(m.group(1)) * 1000, "allocation": {"un": "unconstrained", "eq": "equal_share", "fr": "fair", "bal": "balanced"}[m.group(2)],
               "heldout_oov_token_share": mix["mean_oov_token_share"], "heldout_oov_byte_share": mix["mean_oov_byte_share"],
               "heldout_compression": mix["mean_compression"]}
        bq = (cell.get("oov_parts") or {}).get("bouquet_test", {}).get("macro")
        if bq:
            row.update(bouquet_oov_token_share=bq["mean_oov_token_share"], bouquet_oov_byte_share=bq["mean_oov_byte_share"])
        out.append(row)
    return sorted(out, key=lambda r: (r["allocation"], r["size"]))


def render(rs: list[dict]) -> str:
    head = f"{'allocation':15s}{'size':>9s}{'held-out OOV tokens':>21s}{'held-out OOV bytes':>20s}{'BOUQuET OOV bytes':>19s}"
    lines = [head]
    for r in rs:
        lines.append(f"{r['allocation']:15s}{r['size']:9,d}{r['heldout_oov_token_share']:21.1%}{r['heldout_oov_byte_share']:20.1%}"
                     f"{r.get('bouquet_oov_byte_share', float('nan')):19.1%}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="OOV share against FANTA vocabulary size.")
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--out-sh", required=True)
    e.add_argument("--sizes", default=",".join(map(str, SIZES)))
    e.add_argument("--only", choices=["sweep", "balanced", "all"], default="sweep", help="Which vocabulary cells to emit.")
    b = sub.add_parser("balanced-oov", help="OOV share of the balanced vocabularies (CPU).")
    b.add_argument("--sizes", default=",".join(map(str, BALANCED_SIZES)))
    s = sub.add_parser("summarize")
    s.add_argument("--json-out", default=None)
    args = p.parse_args()
    if args.action == "emit":
        os.makedirs(os.path.dirname(args.out_sh) or ".", exist_ok=True)
        with open(args.out_sh, "w", encoding="utf-8") as f:
            f.write("#!/bin/bash\nset -euo pipefail\n# generated by scripts.robustness.vocab_size_oov emit (CPU only; run through jobs/experiments/run.sh)\n")
            cmds = (commands(tuple(int(x) for x in args.sizes.split(","))) if args.only != "balanced" else []) + (balanced_commands() if args.only != "sweep" else [])
            f.write("\n".join(cmds) + "\n")
        print(f"wrote {args.out_sh}")
        return
    if args.action == "balanced-oov":
        balanced_oov(tuple(int(x) for x in args.sizes.split(",")))
        return
    rs = rows(OOV_DIR)
    print(render(rs))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rs, f, indent=1)


if __name__ == "__main__":
    main()
