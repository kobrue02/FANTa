"""Measure sentence-level content overlap between the eval/tuning and training roles of a data spec."""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from common.data.spec import checks, loader
from common.data.spec.schema import DataSpec, Part, RoleSpec, SpecError, load_spec, spec_hash

DEFAULT_ROLES_A = ("tokenizer_eval", "tuning_dev")
DEFAULT_ROLES_B = ("tokenizer_train_anchor", "tokenizer_train_text", "vocab_harvest")
MAX_EXAMPLES = 5
EXAMPLE_CHARS = 80
_WS = re.compile(r"\s+")


def exact_key(text: str) -> str:
    """The validator's normalisation (checks.content_key): NFKC, casefold, collapsed whitespace."""
    return checks.content_key(text)


def loose_key(text: str) -> str:
    """The exact key with digits, punctuation and symbols removed."""
    k = exact_key(text)
    return _WS.sub(" ", "".join(c for c in k if unicodedata.category(c)[0] not in "NPS")).strip()


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def _short(text: str) -> str:
    t = _WS.sub(" ", text).strip()
    return t if len(t) <= EXAMPLE_CHARS else t[: EXAMPLE_CHARS - 3] + "..."


@dataclass(frozen=True)
class PartRef:
    via_role: str  # the role the user named (tokenizer_eval)
    owner: str  # the role that owns the part (heldout for the mix_heldout ref_role alias)
    part: Part
    claim: checks.Claim

    @property
    def key(self) -> tuple[str, str]:
        return (self.owner, self.part.name)

    def label(self) -> str:
        return f"{self.owner}.{self.part.name}"

    def describe(self) -> dict[str, Any]:
        c = self.claim
        return {"role": self.via_role, "owner_role": self.owner, "part": self.part.name, "source": c.source,
                "hf_split": c.hf_split, "family": c.family}


@dataclass
class SideA:
    """One A part: per language, distinct exact and loose hashes and the count of eligible texts."""

    exact: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    loose: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    n_texts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    n_short: int = 0


@dataclass
class PairStats:
    a: PartRef
    b: PartRef
    n_b: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    hit_exact: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    hit_loose: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    examples: list[dict[str, str]] = field(default_factory=list)
    loose_only_examples: list[dict[str, str]] = field(default_factory=list)
    n_b_short: int = 0
    error: str | None = None


def select_parts(spec: DataSpec, roles: Iterable[str]) -> list[PartRef]:
    out: dict[tuple[str, str], PartRef] = {}
    report = checks.ValidationReport(spec.name)
    for role in roles:
        if role not in spec.roles:
            continue  # a role the spec does not define (e.g. no vocab_harvest) is absent
        by_name = {(o, p.name): p for o, p in spec.resolved_parts(role)}
        for claim in checks._claims(spec, role, report):
            ref = PartRef(role, claim.role, by_name[(claim.role, claim.part)], claim)
            out.setdefault(ref.key, ref)
    return list(out.values())


def flagged_pairs(spec: DataSpec, roles_a: Iterable[str], roles_b: Iterable[str]) -> list[tuple[PartRef, PartRef]]:
    """Pairs of parallel corpora with intersecting languages; same-family pairs are excluded as proven disjoint."""
    pairs = []
    for a in select_parts(spec, roles_a):
        for b in select_parts(spec, roles_b):
            if a.key == b.key or a.claim.family == b.claim.family:
                continue
            if a.claim.family not in checks._PARALLEL_FAMILIES or b.claim.family not in checks._PARALLEL_FAMILIES:
                continue
            if checks._langs_intersect(a.claim.langs, b.claim.langs) == frozenset():
                continue
            pairs.append((a, b))
    return pairs


def _single_part_spec(spec: DataSpec, ref: PartRef, limit: int | None) -> DataSpec:
    """The spec with the owner role reduced to this one part, so iter_role reads exactly it."""
    part = ref.part
    if limit:
        cur = part.caps.docs_per_language or spec.role(ref.owner).caps.docs_per_language
        part = dataclasses.replace(part, caps=dataclasses.replace(part.caps, docs_per_language=min(limit, cur) if cur else limit))
    return dataclasses.replace(spec, roles={**spec.roles, ref.owner: dataclasses.replace(spec.role(ref.owner), parts=(part,))})


def _texts(spec: DataSpec, ref: PartRef, langs: tuple[str, ...] | None, limit: int | None, **kw: Any) -> Iterable[tuple[str, str]]:
    """Yield (canonical lang, text) of one part through the training/eval loader."""
    sub = _single_part_spec(spec, ref, limit)
    # --langs goes to the loader for stream parts only (saves reads). Split parts are loaded whole and filtered here,
    # because the loader's own filter would shrink anchor groups below min_langs=2.
    stream = loader.catalog.source_info(ref.claim.source).kind == "stream"
    for item in loader.iter_role(sub, ref.owner, langs if stream else None, validate_spec=False, **kw):
        for lang, text in item.group.items():
            if langs is not None and lang not in langs:
                continue
            if isinstance(text, bytes):
                text = text.decode("utf-8", errors="replace")
            if isinstance(text, str):
                yield lang, text


def run(
    spec: DataSpec,
    roles_a: Iterable[str] = DEFAULT_ROLES_A,
    roles_b: Iterable[str] = DEFAULT_ROLES_B,
    *,
    langs: tuple[str, ...] | None = None,
    min_chars: int = 20,
    limit_docs_per_language: int | None = None,
    log: Callable[[str], None] = lambda s: None,
    stream_factory: loader.StreamFactory | None = None,
    group_loader: loader.GroupLoader | None = None,
) -> dict[str, Any]:
    """Measure and return the JSON-ready report; stream_factory and group_loader are injectable network hooks."""
    roles_a, roles_b = tuple(roles_a), tuple(roles_b)
    checks.validate(spec).raise_if_errors()
    kw = {k: v for k, v in (("stream_factory", stream_factory), ("group_loader", group_loader)) if v is not None}
    pairs = flagged_pairs(spec, roles_a, roles_b)
    errors: list[dict[str, str]] = []

    a_refs = {a.key: a for a, _ in pairs}
    sides: dict[tuple[str, str], SideA] = {}
    for key, ref in a_refs.items():
        log(f"A  loading {ref.label()} ({ref.claim.source}/{ref.claim.hf_split})")
        side = SideA()
        try:
            for lang, text in _texts(spec, ref, langs, limit_docs_per_language, **kw):
                ek = exact_key(text)
                if len(ek) < min_chars:
                    side.n_short += 1
                    continue
                side.n_texts[lang] += 1
                side.exact[lang].add(h64(ek))
                lk = loose_key(text)
                if len(lk) >= min_chars:
                    side.loose[lang].add(h64(lk))
        except Exception as e:  # network or auth failures must not lose the other pairs
            errors.append({"part": ref.label(), "side": "a", "error": f"{type(e).__name__}: {e}"})
        sides[key] = side

    stats: dict[tuple[tuple[str, str], tuple[str, str]], PairStats] = {(a.key, b.key): PairStats(a, b) for a, b in pairs}
    by_b: dict[tuple[str, str], list[PairStats]] = defaultdict(list)
    b_refs = {}
    for (ak, bk), st in stats.items():
        by_b[bk].append(st)
        b_refs[bk] = st.b
    for bk, sts in by_b.items():
        ref = b_refs[bk]
        log(f"B  streaming {ref.label()} ({ref.claim.source}/{ref.claim.hf_split}) against {[s.a.label() for s in sts]}")
        try:
            for lang, text in _texts(spec, ref, langs, limit_docs_per_language, **kw):
                ek = exact_key(text)
                if len(ek) < min_chars:
                    for st in sts:
                        st.n_b_short += 1
                    continue
                he = h64(ek)
                lk = loose_key(text)
                hl = h64(lk) if len(lk) >= min_chars else None
                for st in sts:
                    side = sides[st.a.key]
                    if lang not in side.exact:
                        continue
                    st.n_b[lang] += 1
                    if he in side.exact[lang]:
                        st.hit_exact[lang].add(he)
                        if len(st.examples) < MAX_EXAMPLES:
                            st.examples.append({"lang": lang, "text": _short(text)})
                    if hl is not None and hl in side.loose.get(lang, ()):
                        st.hit_loose[lang].add(hl)
                        if he not in side.exact[lang] and len(st.loose_only_examples) < MAX_EXAMPLES:
                            st.loose_only_examples.append({"lang": lang, "text": _short(text)})
        except Exception as e:
            for st in sts:
                st.error = f"{type(e).__name__}: {e}"
            errors.append({"part": ref.label(), "side": "b", "error": f"{type(e).__name__}: {e}"})

    pair_reports = []
    union_hits: set[tuple[tuple[str, str], str, int]] = set()
    union_total: set[tuple[tuple[str, str], str, int]] = set()
    for st in stats.values():
        side = sides[st.a.key]
        langs_both = sorted(set(side.exact) & set(st.n_b))
        per_lang = {}
        for lang in langs_both:
            na = len(side.exact[lang])
            per_lang[lang] = {
                "n_a": side.n_texts[lang], "n_a_distinct": na, "n_b": st.n_b[lang],
                "exact_overlap": len(st.hit_exact.get(lang, ())), "exact_pct_of_a": 100.0 * len(st.hit_exact.get(lang, ())) / na,
                "loose_overlap": len(st.hit_loose.get(lang, ())),
                "loose_pct_of_a": 100.0 * len(st.hit_loose.get(lang, ())) / max(len(side.loose.get(lang, ())), 1),
            }
            union_total.update((st.a.key, lang, x) for x in side.exact[lang])
            union_hits.update((st.a.key, lang, x) for x in st.hit_exact.get(lang, ()))
        n_a = sum(v["n_a"] for v in per_lang.values())
        n_ad = sum(v["n_a_distinct"] for v in per_lang.values())
        ex = sum(v["exact_overlap"] for v in per_lang.values())
        lo = sum(v["loose_overlap"] for v in per_lang.values())
        pair_reports.append({
            "a": st.a.describe(), "b": st.b.describe(), "languages_compared": len(per_lang),
            "n_a": n_a, "n_a_distinct": n_ad, "n_b": sum(v["n_b"] for v in per_lang.values()),
            "n_a_short_skipped": side.n_short, "n_b_short_skipped": st.n_b_short,
            "exact": {"measure": "identical text after NFKC + casefold + whitespace collapse", "n_overlap": ex,
                      "pct_of_a": 100.0 * ex / n_ad if n_ad else 0.0},
            "loose": {"measure": "SECOND, LOOSER measure: exact key with digits/punctuation/symbols also removed (superset of exact)",
                      "n_overlap": lo, "pct_of_a": 100.0 * lo / n_ad if n_ad else 0.0},
            "examples": st.examples, "loose_only_examples": st.loose_only_examples,
            "per_language": per_lang, "error": st.error,
        })
    n_total, n_hit = len(union_total), len(union_hits)
    pct = 100.0 * n_hit / n_total if n_total else 0.0
    verdict = f"OVERLAP FOUND: {n_hit} sentences ({pct:.2f}% of eval side)" if n_hit else "no exact overlap"
    if errors:
        verdict += f" [INCOMPLETE: {len(errors)} part(s) failed to load]"
    return {
        "spec": spec.name, "spec_hash": spec_hash(spec), "roles_a": list(roles_a), "roles_b": list(roles_b),
        "langs": "all" if langs is None else list(langs), "min_chars": min_chars,
        "limit_docs_per_language": limit_docs_per_language,
        "pairs_flagged_by_validator": len(pairs), "pairs": pair_reports,
        "summary": {"n_a_distinct": n_total, "exact_overlap_sentences": n_hit, "exact_overlap_pct_of_eval": pct, "verdict": verdict},
        "load_errors": errors,
    }


def render(report: dict[str, Any], worst: int = 5) -> str:
    lines = [f"content overlap, spec {report['spec']!r} (min_chars={report['min_chars']}, langs={report['langs']}, "
             f"limit/lang={report['limit_docs_per_language']}): {report['pairs_flagged_by_validator']} pair(s)"]
    hdr = f"{'A part':28s} {'B part':28s} {'n_a':>8s} {'n_b':>9s} {'exact':>7s} {'%A':>6s} {'loose*':>7s} {'%A':>6s}  worst languages (exact)"
    lines += [hdr, "-" * len(hdr)]
    for p in report["pairs"]:
        w = sorted(((v["exact_overlap"], k) for k, v in p["per_language"].items() if v["exact_overlap"]), reverse=True)[:worst]
        lines.append(f"{p['a']['owner_role'] + '.' + p['a']['part']:28.28s} {p['b']['owner_role'] + '.' + p['b']['part']:28.28s} "
                     f"{p['n_a_distinct']:8d} {p['n_b']:9d} {p['exact']['n_overlap']:7d} {p['exact']['pct_of_a']:6.2f} "
                     f"{p['loose']['n_overlap']:7d} {p['loose']['pct_of_a']:6.2f}  "
                     + (", ".join(f"{k}:{n}" for n, k in w) or "-") + (f"  ERROR {p['error']}" if p["error"] else ""))
    lines.append("* loose = second, looser measure (digits/punctuation/symbols stripped), superset of exact")
    for p in report["pairs"]:
        for e in p["examples"]:
            lines.append(f"  example {p['a']['part']} x {p['b']['part']} [{e['lang']}]: {e['text']}")
    for e in report["load_errors"]:
        lines.append(f"  LOAD ERROR {e['part']} ({e['side']}): {e['error']}")
    lines.append(report["summary"]["verdict"])
    return "\n".join(lines)


def _csv(s: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in s.split(",") if x.strip())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Measure sentence overlap between the eval and training roles of a data spec.")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--roles-a", default=",".join(DEFAULT_ROLES_A), help="Eval/tuning roles.")
    ap.add_argument("--roles-b", default=",".join(DEFAULT_ROLES_B), help="Training roles.")
    ap.add_argument("--langs", default="all", help="'all' or comma-separated canonical keys.")
    ap.add_argument("--min-chars", type=int, default=20)
    ap.add_argument("--out", default="output/results/spec_content_overlap.json")
    ap.add_argument("--limit-docs-per-language", type=int, default=None, help="Cap per part and language for a quick look.")
    args = ap.parse_args(argv)
    spec = load_spec(args.spec)
    langs = None if args.langs == "all" else _csv(args.langs)
    try:
        report = run(spec, _csv(args.roles_a), _csv(args.roles_b), langs=langs, min_chars=args.min_chars,
                     limit_docs_per_language=args.limit_docs_per_language, log=lambda s: print(s, file=sys.stderr, flush=True))
    except SpecError as e:
        raise SystemExit(f"spec does not validate:\n{e}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(render(report))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
