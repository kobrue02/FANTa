"""Coverage of a prepared morphology-gold directory against BOUQuET test and the mix languages."""

import argparse
import os
from collections import Counter

from common.data.languages import lang_codes
from common.data.morphology import extra as morphology_gold_extra
from common.data.morphology.gold import load_morphology_gold

_STEMS = os.path.join(lang_codes.KEYSET_DIR, "bouquet_test_stems.txt")


def coverage_rows(gold: dict[str, dict]) -> list[dict]:
    """Return one row per gold key with its canonical key, mix membership, stems, sources and counts."""
    stems = lang_codes.read_keyset(_STEMS)
    stem_canon = {s: lang_codes.normalize_key(s, "bouquet") for s in stems}
    rows = []
    for raw, words in sorted(gold.items()):
        res = lang_codes.normalize(raw)
        tags = Counter(tag for _m, tag in words.values())
        rows.append({
            "key": raw, "canonical": res.canonical, "status": res.status, "in_mix": res.in_mix,
            "bouquet": [s for s in stems if res.canonical is not None and stem_canon[s] == res.canonical],
            "sources": dict(tags), "licences": morphology_gold_extra.licences_of(tags), "words": len(words),
            "concatenating": sum(1 for w, (m, _t) in words.items() if "".join(m) == w),
        })
    return rows


def uncovered(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Return BOUQuET stems and mix languages without gold words."""
    stems = lang_codes.read_keyset(_STEMS)
    covered_stems = {s for r in rows for s in r["bouquet"]}
    covered_canon = {r["canonical"] for r in rows if r["canonical"]}
    return [s for s in stems if s not in covered_stems], [m for m in lang_codes.CANONICAL if m not in covered_canon]


def render(rows: list[dict]) -> str:
    lines = ["key | canonical | status | in_mix | BOUQuET stems | words | concatenating | sources | licences (new sources)"]
    for r in rows:
        lines.append(f"{r['key']} | {r['canonical']} | {r['status']} | {r['in_mix']} | {','.join(r['bouquet']) or '-'} | "
                     f"{r['words']} | {r['concatenating']} | {r['sources']} | {r['licences'] or '-'}")
    no_stem, no_mix = uncovered(rows)
    if any(morphology_gold_extra.SOURCE_INFO.get(t, {}).get("noncommercial") for r in rows for t in r["sources"]):
        lines.append("NOTICE: contains CC BY-NC data (UniSegments KCIS/PerSegLex): research use only; cite UniSegments 1.0, "
                     "CTexT/SADiLaR, MorphyNet, MorphScore/UD (licences per tag: source_metadata.json).")
    unmapped = [r["key"] for r in rows if r["canonical"] is None]
    lines += [f"gold languages: {len(rows)}; BOUQuET stems covered: {len(lang_codes.read_keyset(_STEMS)) - len(no_stem)}"
              f"/{len(lang_codes.read_keyset(_STEMS))}; mix languages covered: {len(lang_codes.CANONICAL) - len(no_mix)}"
              f"/{len(lang_codes.CANONICAL)}",
              f"gold keys with no canonical key (dropped by the spec path): {unmapped or 'none'}",
              f"BOUQuET stems without gold ({len(no_stem)}): {' '.join(no_stem)}",
              f"mix languages without gold ({len(no_mix)}): {' '.join(no_mix)}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print gold-language coverage vs BOUQuET and the mix.")
    parser.add_argument("--gold-dir", default="data/morphology_gold")
    print(render(coverage_rows(load_morphology_gold(parser.parse_args(argv).gold_dir))))


if __name__ == "__main__":
    main()
