"""Computes the OOV share of every vocabulary cell from cached spans (CPU job of vs_sweep)."""

import argparse
import json
import os
import pickle
import sys
import time

from common.eval import mix_heldout
from common.utils.run_info import PROVENANCE_SUFFIX
from systems.tokenization.vocab_alloc import names, origin, spans_cache



def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute the OOV share of every vocabulary cell from cached spans.")
    p.add_argument("--spans", required=True, help="Span-count cache of vocab_alloc.spans.")
    p.add_argument("--vocab-dir", required=True, help="Directory of the vocabularies built by vocab_alloc.cli.")
    p.add_argument("--sizes", required=True)
    p.add_argument("--allocations", required=True)
    p.add_argument("--out-dir", required=True, help="Directory of the per-cell result JSONs.")
    return p


def main(argv: list[str] | None = None) -> list[str]:
    args = build_arg_parser().parse_args(argv)
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    rules = [x.strip() for x in args.allocations.split(",") if x.strip()]
    spans_id = origin.file_identity(args.spans)
    with open(args.spans, "rb") as f:
        cache = pickle.load(f)
    spans_prov = args.spans + PROVENANCE_SUFFIX
    spans_meta = json.load(open(spans_prov)) if os.path.exists(spans_prov) else None
    os.makedirs(args.out_dir, exist_ok=True)
    written = []
    for v in sizes:
        for al in rules:
            stem = names.cell_stem("fanta", v, al)
            vocab_path = os.path.join(args.vocab_dir, stem + ".json")
            vocab = mix_heldout.load_vocab_bytes(vocab_path)
            res = spans_cache.oov_for_vocab(cache, vocab)
            out = os.path.join(args.out_dir, stem + ".json")
            payload = {f"vs_oov_{stem}": res}
            payload["_provenance"] = {"kind": "vs_fanta_oov", "allocation": al, "vocab_size_requested": v, "realised_vocab_size": len(vocab), "vocab": origin.file_identity(vocab_path),
                                      "spans_cache": spans_id, "spans_provenance": spans_meta, "argv": list(sys.argv), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            origin.write_json(out, payload)
            origin.write_json(out + PROVENANCE_SUFFIX, payload["_provenance"])
            print(f"{al:13s} V={v}: OOV token share (mix held-out, macro) {res['eval_parts']['mix_heldout']['macro'].get('mean_oov_token_share')}", flush=True)
            written.append(out)
    return written


if __name__ == "__main__":
    main()
