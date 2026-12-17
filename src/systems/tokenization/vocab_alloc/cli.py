"""Builds FANTA vocabularies of several sizes and allocation rules from one token-frequency pickle."""

import argparse
import os
import pickle
import sys
import time
from typing import Any

from common.utils import vocab
from common.utils.run_info import PROVENANCE_SUFFIX
from systems.tokenization.fair_vocab import select
from systems.tokenization.vocab_alloc import allocate, names, origin

RULE_TEXT = {
    "unconstrained": "global top-V multi-byte spans by total count, no per-language minimum",
    "equal_share": "per language its top V//L multi-byte spans (shared spans counted once), then a top-up by turns to exactly V distinct spans",
    "fair": "fair_vocab.select_fair_spans: worst-uncovered-language-first greedy (multi-byte spans only)",
    "balanced": "REFERENCE: common.utils.vocab.vocab_with_stats_balanced (per-language floor V//L incl. single bytes, then global fill) = the extraction default",
}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build FANTA lookup vocabularies from saved token frequencies.")
    p.add_argument("--load-token-freq", required=True, help="Pickle of per-language span counts.")
    p.add_argument("--vocab-size", type=int, default=None, help="Size of a single cell.")
    p.add_argument("--allocation", choices=[*names.ALLOCATIONS, *allocate.REFERENCE_RULES], default=None)
    p.add_argument("--out", default=None, help="Vocabulary JSON path of a single cell.")
    p.add_argument("--sizes", default=None, help="Comma-separated vocabulary sizes of the grid.")
    p.add_argument("--allocations", default=None, help="Comma-separated allocation rules of the grid.")
    p.add_argument("--out-dir", default=None, help="Output directory of the grid.")
    p.add_argument("--fair-target", choices=select.TARGETS, default="tokens", help="Target of the `fair` rule.")
    p.add_argument("--spec", default=None, help="Data spec behind the token frequencies (hashed into the provenance).")
    p.add_argument("--segmenter-checkpoint", dest="tokenizer_checkpoint", default=None,
                   help="FANTA checkpoint that produced the token frequencies (hashed into the provenance).")
    p.add_argument("--segmenter-run", dest="tokenizer_run", default="", help="Free-text id of that tokenizer run.")
    return p


def plan_cells(args: argparse.Namespace) -> list[tuple[int, str, str]]:
    """Returns (vocab_size, allocation, path) for each requested cell."""
    if args.sizes or args.allocations or args.out_dir:
        if not (args.sizes and args.allocations and args.out_dir) or args.vocab_size or args.allocation or args.out:
            raise SystemExit("grid mode needs --sizes, --allocations and --out-dir (and none of --vocab-size/--allocation/--out)")
        sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
        rules = [x.strip() for x in args.allocations.split(",") if x.strip()]
        bad = [r for r in rules if r not in (*names.ALLOCATIONS, *allocate.REFERENCE_RULES)]
        if bad:
            raise SystemExit(f"unknown allocation(s) {bad}")
        return [(v, a, os.path.join(args.out_dir, names.cell_stem("fanta", v, a) + ".json")) for v in sizes for a in rules]
    if not (args.vocab_size and args.allocation and args.out):
        raise SystemExit("give --vocab-size, --allocation and --out (one cell), or --sizes/--allocations/--out-dir (grid)")
    return [(args.vocab_size, args.allocation, args.out)]


def cell_provenance(args: argparse.Namespace, size: int, allocation: str, out: str, entries: list[Any], ids: dict[str, Any], token_freq: dict[str, Any]) -> dict[str, Any]:
    multi = sum(1 for e in entries if len(e[0]) > 1)
    return {
        "kind": "vocab_alloc", "system": "fanta", "allocation": allocation, "rule": RULE_TEXT[allocation], "fair_target": args.fair_target if allocation == "fair" else None,
        "vocab_size_requested": size, "realised_vocab_size": len(entries), "realised_multibyte_spans": multi, "realised_equals_requested": len(entries) == size,
        "num_languages": len(token_freq), "vocab_json": out, "vocab_stats_json": out[: -len(".json")] + "_stats.json",
        "token_freq": ids["token_freq"], "spec": ids["spec"], "segmenter": {"run": args.tokenizer_run, **(ids["segmenter"] or {})} if ids["segmenter"] or args.tokenizer_run else None,
        "argv": list(sys.argv), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(argv: list[str] | None = None) -> list[str]:
    args = build_arg_parser().parse_args(argv)
    cells = plan_cells(args)
    ids = {"token_freq": origin.file_identity(args.load_token_freq), "spec": origin.spec_identity(args.spec),
           "segmenter": origin.file_identity(args.tokenizer_checkpoint)}
    print(f"loading token_freq from {args.load_token_freq} ...", flush=True)
    with open(args.load_token_freq, "rb") as f:
        token_freq = pickle.load(f)
    print(f"loaded token_freq for {len(token_freq)} languages; {len(cells)} cell(s)", flush=True)
    written = []
    for size, allocation, out in cells:
        entries = allocate.allocate(token_freq, size, allocation, args.fair_target)
        if len(entries) < size:
            print(f"warning: {allocation} V={size}: only {len(entries)} entries (fewer distinct spans than the requested size)", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        vocab.save_vocab_json(entries, out)
        stats_out = out[: -len(".json")] + "_stats.json" if out.endswith(".json") else out + "_stats.json"
        vocab.save_vocab_stats(entries, stats_out)
        prov = cell_provenance(args, size, allocation, out, entries, ids, token_freq)
        prov["vocab_stats_json"] = stats_out
        origin.write_json(out + PROVENANCE_SUFFIX, prov)
        print(f"{allocation:13s} V={size}: {len(entries)} entries -> {out}", flush=True)
        written.append(out)
    return written


if __name__ == "__main__":
    main()
