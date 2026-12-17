"""Score the rule-based word_splitter and char_splitter baselines for the tokenizer comparison."""

import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np

from common.eval import cross_tokenizer
from scripts.robustness import span_accounting
from scripts.robustness.tokenizer_runs import restrict, run_row
from scripts import constants

ANCHOR = "eng_Latn"
STEMS = constants.BOUQUET_STEMS
NAMES = {"word_splitter": "Word splitter", "char_splitter": "Character splitter"}


def char_spans(raw: bytes) -> list[bytes]:
    """One span per Unicode character, partitioning the input bytes."""
    return [c.encode("utf-8") for c in raw.decode("utf-8", errors="replace")]


SYSTEMS = {"word_splitter": span_accounting.word_spans, "char_splitter": char_spans}


def evaluate(groups: list[dict[str, str]]) -> dict[str, dict]:
    """Return {system: evaluate_on_groups result without span counters}."""
    langs = {lang for g in groups for lang in g}
    out = {}
    for name, fn in SYSTEMS.items():
        res = cross_tokenizer.evaluate_on_groups({lang: fn for lang in langs}, groups, anchor_lang=ANCHOR)
        res.pop("token_freq", None)
        out[name] = res
    return out


def read_stems(path: str = STEMS) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip() and not l.startswith("#")}


def level_means(token_parity: dict[str, float]) -> dict[int, float]:
    """Mean parity per Joshi resource level."""
    from common.data.languages import lang2tax

    levels, _ = lang2tax.load_resource_levels(sorted(token_parity))
    by = defaultdict(list)
    for lang, lv in levels.items():
        by[lv].append(token_parity[lang])
    return {lv: float(np.mean(v)) for lv, v in sorted(by.items())}


def latex_rows(results: dict[str, dict], stems: set[str]) -> str:
    rows, level_rows = [], []
    for name, res in results.items():
        r = restrict(res, stems)
        s = run_row(r)
        rows.append(f"{NAMES[name]} & -- & {s['compression']:.2f} & {s['gini']:.3f} & {s['spread']:.2f} \\\\")
        lm = level_means(r["token_parity"])
        level_rows.append(f"{NAMES[name]} & " + " & ".join(f"{lm[lv]:.2f}" for lv in sorted(lm)) + " \\\\")
    return "tab:tokenizer-comparison rows (Tokenizer & Vocabulary & Compression & Gini & Parity spread):\n" + "\n".join(rows) + \
        "\n\ntab:parity-by-level rows (levels 0 to 5):\n" + "\n".join(level_rows)


def morphology(gold_dir: str, out_dir: str) -> dict[str, dict]:
    """Morphological alignment of both segmentations with the held-out protocol of configs/eval/morphology_final.yml."""
    from common.data.morphology import gold as pmg
    from common.eval import morph_protocol, morphology as morph

    gold = pmg.load_morphology_gold(gold_dir, sources=None)
    selected, info = morph_protocol.select_gold(gold, morph_protocol.HELDOUT, 0.2, [])
    info["split_source"] = "default"
    info["key_space"] = "raw"
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for name, fn in SYSTEMS.items():
        res = morph.evaluate_morphological_segmentation({lang: fn for lang in selected}, selected)
        info_n = {**info, "languages_scored": sorted(res)}
        out[name] = {"morphology": res, "morphology_protocol": info_n}
        with open(os.path.join(out_dir, f"{name}_morphology.json"), "w", encoding="utf-8") as f:
            json.dump({name: out[name], "_provenance": {"eval": {"data_source": "bouquet_test", "key_space": "raw", "morphology_protocol": info_n}}}, f, indent=1)
    return out


def merge(comparison: str, baselines: str, out: str) -> int:
    """Write a copy of the comparison file with the baselines added and return the number of entries."""
    with open(comparison, encoding="utf-8") as f:
        data = json.load(f)
    with open(baselines, encoding="utf-8") as f:
        extra = {k: v for k, v in json.load(f).items() if k in SYSTEMS}
    data.update(extra)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return len(data)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate word- and character-splitting baseline tokenizers.")
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default=None, help="Pickle cache of the BOUQuET test groups.")
    p.add_argument("--latex", action="store_true", help="Also print the table rows.")
    p.add_argument("--morphology-gold-dir", default=None, help="Also score morphological alignment.")
    p.add_argument("--merge-into", default=None, help="Comparison JSON to copy with the two entries added.")
    args = p.parse_args()
    if args.cache and os.path.exists(args.cache):
        with open(args.cache, "rb") as f:
            groups = pickle.load(f)
    else:
        from common.data.sources import oldi_data

        groups = oldi_data.load_bouquet_test("all")
        if args.cache:
            with open(args.cache, "wb") as f:
                pickle.dump(groups, f)
    results = evaluate(groups)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({**results, "_provenance": {"split": "bouquet_test", "anchor": ANCHOR, "groups": len(groups), "systems": list(SYSTEMS)}}, f, indent=1)
    print(f"wrote {args.out} ({len(groups)} groups, {len(results['word_splitter']['token_parity'])} languages)")
    if args.latex:
        print(latex_rows(results, read_stems()))
    if args.morphology_gold_dir:
        for name, r in morphology(args.morphology_gold_dir, "output/results/morphology_final").items():
            m = r["morphology"]
            print(f"{name}: {len(m)} languages, MED {np.mean([v['med'] for v in m.values()]):.3f}, consistency F1 {np.mean([v['consistency_f1'] for v in m.values()]):.3f}")
    if args.merge_into:
        merged = os.path.splitext(args.out)[0] + "_merged.json"
        print(f"wrote {merged} ({merge(args.merge_into, args.out, merged)} entries)")


if __name__ == "__main__":
    main()
