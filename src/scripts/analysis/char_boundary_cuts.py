"""Share of span boundaries per language where a tokenizer cuts inside a UTF-8 character."""

import argparse
import json
import statistics

from common.utils import utf8_snap
from common.data.sources import oldi_data
from systems.pretraining import tokenizer_adapter
from scripts import constants

FANTA_CHECKPOINT = constants.FINAL_FANTA_TOKENIZER
FANTA_VOCAB = constants.FINAL_FANTA_VOCAB


def cut_stats(spans: list[bytes]) -> tuple[int, int]:
    """Return (boundaries between consecutive spans, those that fall inside a character)."""
    nonempty = [s for s in spans if s]
    return max(len(nonempty) - 1, 0), sum((s[0] & 0xC0) == 0x80 for s in nonempty[1:])


def main() -> None:
    p = argparse.ArgumentParser(description="Share of tokenizer cuts inside a UTF-8 character, per BOUQuET language.")
    p.add_argument("--num-groups", type=int, default=100)
    p.add_argument("--bpe-checkpoint", default=None, help="BPE tokenizer JSON to measure instead of FANTA (with --no-fanta).")
    p.add_argument("--no-fanta", action="store_true")
    p.add_argument("--output", default=None)
    args = p.parse_args()
    if args.no_fanta and not args.bpe_checkpoint:
        p.error("--no-fanta needs --bpe-checkpoint")
    if args.no_fanta:
        adapter = tokenizer_adapter.TokenizerAdapter.load("bpe", args.bpe_checkpoint)
    else:
        adapter = tokenizer_adapter.TokenizerAdapter.load("fanta", FANTA_CHECKPOINT, vocab_json_path=FANTA_VOCAB)
    totals: dict[str, list[int]] = {}
    for group in oldi_data.load_bouquet_test("all")[: args.num_groups]:
        for lang, text in group.items():
            if args.no_fanta:
                spans = [adapter._id_to_bytes[i] for i in adapter.encode(text)]
            else:
                spans = adapter._induce_fn(text.encode("utf-8"), None)  # type: ignore[misc]
            n, mid = cut_stats(spans)
            t = totals.setdefault(lang, [0, 0])
            t[0] += n
            t[1] += mid
    share = {lang: mid / n for lang, (n, mid) in totals.items() if n}
    for lang, s in sorted(share.items(), key=lambda kv: -kv[1])[:15]:
        print(f"{lang:22s} {s:6.1%} of cuts inside a character")
    print(f"languages {len(share)}; median {statistics.median(share.values()):.1%}; share > 10%: {sum(v > 0.1 for v in share.values())}")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": args.bpe_checkpoint if args.no_fanta else FANTA_CHECKPOINT, "snapped": utf8_snap.enabled(), "num_groups": args.num_groups, "share_cuts_inside_character": share,
                       "counts": totals}, f, indent=1)


if __name__ == "__main__":
    main()
