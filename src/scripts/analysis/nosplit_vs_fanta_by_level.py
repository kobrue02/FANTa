"""Held-out bits/byte per resource level of mid-size FANTA with aligned character boundaries, old FANTA and BPE."""

import argparse
from collections import defaultdict

import numpy as np

from scripts.analysis.resource_level_downstream import BPB_SOURCES, ROOT, level_of, load_json

FOCUS = ("zh", "ja", "ko", "th", "km", "lo", "my", "bo", "wuu", "ml", "kn")

NOSPLIT_PREFIX = "results/nosplit_mid_decoder"
OLD = "m5_a0.2.decoder.s0"
DEFAULT_BPE = "bpe.decoder.s0"


def bpb(path: str) -> dict[str, float] | None:
    d = load_json(path)
    return None if d is None else {lang: v["bits_per_byte"] for lang, v in d["languages"].items()}


def level_table(title: str, new: dict[str, float], old: dict[str, float], bpe: dict[str, float]) -> None:
    langs = sorted(set(new) & set(old) & set(bpe))
    groups: dict[int, list[str]] = defaultdict(list)
    for lang in langs:
        if (lvl := level_of(lang)) is not None:
            groups[lvl].append(lang)
    print(f"\n== {title}: {len(langs)} common languages")
    print("level   n   nosplit    old    BPE   nosplit-old  win%   nosplit-BPE   old-BPE")
    for lvl, ls in sorted(groups.items()):
        m = {k: np.mean([d[l] for l in ls]) for k, d in (("n", new), ("o", old), ("b", bpe))}
        win = np.mean([new[l] < old[l] for l in ls])
        print(f"  {lvl}  {len(ls):3d}   {m['n']:.3f}   {m['o']:.3f}  {m['b']:.3f}   {m['n'] - m['o']:+.3f}    {win:4.0%}   {m['n'] - m['b']:+.3f}      {m['o'] - m['b']:+.3f}")
    print(f"  all {len(langs):3d}   {np.mean([new[l] for l in langs]):.3f}   {np.mean([old[l] for l in langs]):.3f}  {np.mean([bpe[l] for l in langs]):.3f}"
          f"   {np.mean([new[l] - old[l] for l in langs]):+.3f}    {np.mean([new[l] < old[l] for l in langs]):4.0%}")
    print("focus languages (nosplit / old / BPE):")
    for l in FOCUS:
        if l in langs:
            print(f"  {l:4s} {new[l]:.3f} / {old[l]:.3f} / {bpe[l]:.3f}   nosplit-old {new[l] - old[l]:+.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Held-out bits per byte of nosplit FANTA, old FANTA and BPE by resource level.")
    p.parse_args()
    for src in BPB_SOURCES:
        new = bpb(f"{NOSPLIT_PREFIX}_{src}.json")
        old = bpb(f"{ROOT}/bpb/{OLD}_{src}.json")
        bpe = bpb(f"{ROOT}/bpb/{DEFAULT_BPE}_{src}.json")
        if new and old and bpe:
            level_table(f"held-out bits/byte, {src}", new, old, bpe)
        else:
            print(f"\n{src}: missing file (nosplit {bool(new)}, old {bool(old)}, bpe {bool(bpe)})")


if __name__ == "__main__":
    main()
