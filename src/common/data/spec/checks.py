"""Validate that a spec's roles are disjoint where required and every split is explicit."""

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import product

from common.data.languages import lang_codes
from common.data.spec import catalog
from common.data.spec.schema import DataSpec, Part, SpecError

EVAL_SIDE = ("tokenizer_eval", "heldout")
TRAIN_SIDE = ("tokenizer_train_text", "tokenizer_train_anchor", "vocab_harvest", "pretrain")
TUNING_SIDE = ("tuning_dev",)
_PAIRS = [(e, t) for e, t in product(EVAL_SIDE, TRAIN_SIDE + TUNING_SIDE)] + [(u, t) for u, t in product(TUNING_SIDE, TRAIN_SIDE)]
_PARALLEL_FAMILIES = ("oldi_seed", "flores_plus", "bouquet", "smol", "opus100")


@dataclass(frozen=True)
class Issue:
    level: str
    code: str
    message: str


@dataclass
class ValidationReport:
    spec_name: str
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        lines = [f"data spec {self.spec_name!r}: {len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        lines += [f"  {i.level.upper():7s} [{i.code}] {i.message}" for i in sorted(self.issues, key=lambda i: (i.level, i.code))]
        return "\n".join(lines)

    def raise_if_errors(self) -> None:
        if self.errors:
            raise SpecError(self.render())


@dataclass(frozen=True)
class Claim:
    """The base-unit range or split name and the languages that one part reads."""

    role: str
    part: str
    source: str
    family: str
    kind: str
    langs: frozenset[str] | None  # None = wildcard
    hf_split: str | None
    start: int
    stop: float  # inf when open

    def describe(self) -> str:
        where = self.hf_split if self.kind == "split" else f"positions [{self.start}, {'inf' if self.stop == float('inf') else int(self.stop)})"
        return f"{self.role}.{self.part} ({self.source}, {where})"


def _claims(spec: DataSpec, role: str, report: ValidationReport) -> list[Claim]:
    out = []
    for owner, part in spec.resolved_parts(role):
        if part.corpus not in spec.corpora:
            continue  # reported by _check_part
        try:
            info = catalog.source_info(spec.corpora[part.corpus].source)
            langs = catalog.expand_languages(part.languages, info.name)
        except (KeyError, ValueError):
            continue
        start, stop = part.split.bounds()
        out.append(Claim(owner, part.name, info.name, info.family, info.kind, None if langs is None else frozenset(langs),
                         part.split.hf_split, start * info.unit, float("inf") if stop is None else stop * info.unit))
    return out


def _check_part(spec: DataSpec, role: str, part: Part, report: ValidationReport) -> None:
    where = f"{role}.{part.name}"
    if part.ref_role:
        if part.ref_role not in spec.roles:
            report.issues.append(Issue("error", "bad_ref", f"{where}: ref_role {part.ref_role!r} is not a role of this spec"))
        return
    if part.corpus not in spec.corpora:
        report.issues.append(Issue("error", "unknown_corpus", f"{where}: corpus {part.corpus!r} is not defined (defined: {sorted(spec.corpora)})"))
        return
    source = spec.corpora[part.corpus].source
    try:
        info = catalog.source_info(source)
    except KeyError as e:
        report.issues.append(Issue("error", "bad_source", f"{where}: {e.args[0]}"))
        return
    s = part.split
    if info.kind == "split":
        if s.hf_split is None:
            report.issues.append(Issue("error", "implicit_split", f"{where}: {source} needs an explicit hf_split ({sorted(info.splits)})"))
        elif s.hf_split not in info.splits:
            report.issues.append(Issue("error", "bad_split", f"{where}: {source} has no split {s.hf_split!r} (has {sorted(info.splits)})"))
    else:
        if s.hf_split not in info.splits:
            report.issues.append(Issue("error", "implicit_split", f"{where}: {source} needs hf_split 'train' plus an explicit position range"))
        if s.start is None:
            report.issues.append(Issue("error", "implicit_range", f"{where}: stream source {source} needs an explicit split.start (and stop, or open)"))
    if s.start is not None and s.stop is not None and s.stop < s.start:
        report.issues.append(Issue("error", "bad_range", f"{where}: stop {s.stop} < start {s.start}"))
    try:
        langs = catalog.expand_languages(part.languages, source)
    except ValueError as e:
        report.issues.append(Issue("error", "bad_languages", f"{where}: {e}"))
        return
    if langs is not None:
        if len(set(langs)) != len(langs):
            report.issues.append(Issue("error", "duplicate_languages", f"{where}: duplicate language keys"))
        for lang in langs:
            res = lang_codes.normalize(lang)
            if res.canonical != lang:
                hint = f"; use {res.canonical!r}" if res.canonical else f" ({res.status}: {res.reason})"
                report.issues.append(Issue("error", "noncanonical_language", f"{where}: {lang!r} is not a canonical key{hint}"))
        if info.name in ("fineweb2", "wikipedia", "opus100_docs", "fineweb_edu_en"):
            unsupported = sorted(set(langs) - set(lang_codes.mix_languages_of(info.name)))
            if unsupported:
                report.issues.append(Issue("error", "unsupported_language", f"{where}: {source} does not supply {unsupported}"))
    caps = spec.effective_caps(role, part)
    for name in ("docs_per_language", "bytes_per_language", "max_doc_bytes", "max_groups", "min_bytes_per_language"):
        v = getattr(caps, name)
        if v is not None and (not isinstance(v, int) or v <= 0):
            report.issues.append(Issue("error", "bad_cap", f"{where}: caps.{name} must be a positive int, got {v!r}"))
    if caps.plan_fraction is not None and not 0 < caps.plan_fraction <= 1:
        report.issues.append(Issue("error", "bad_cap", f"{where}: caps.plan_fraction must be in (0, 1]"))
    if caps.plan_fraction is not None and spec.role(role).plan is None and role != "vocab_harvest":
        report.issues.append(Issue("warning", "plan_fraction_without_plan", f"{where}: plan_fraction needs the role's plan"))
    rng_len = None if s.stop is None else s.stop - (s.start or 0)
    if rng_len is not None and caps.docs_per_language and caps.docs_per_language > rng_len:
        report.issues.append(Issue("warning", "cap_exceeds_range", f"{where}: docs_per_language {caps.docs_per_language} > range length {rng_len}"))
    if part.share is not None and part.share <= 0:
        report.issues.append(Issue("error", "bad_share", f"{where}: share must be positive"))


def _check_role(spec: DataSpec, role: str, report: ValidationReport) -> None:
    rs = spec.role(role)
    if not rs.parts:
        report.issues.append(Issue("error", "empty_role", f"{role}: no parts"))
    names = [p.name for p in rs.parts]
    if len(set(names)) != len(names):
        report.issues.append(Issue("error", "duplicate_part", f"{role}: part names are not unique: {names}"))
    for part in rs.parts:
        _check_part(spec, role, part, report)
    sm = rs.sampling
    if sm.anchor_fraction is not None and not 0 <= sm.anchor_fraction <= 1:
        report.issues.append(Issue("error", "bad_sampling", f"{role}: anchor_fraction must be in [0, 1]"))
    for p in sm.schedule:
        if not (0 <= p.progress <= 1 and 0 <= p.anchor_fraction <= 1):
            report.issues.append(Issue("error", "bad_sampling", f"{role}: schedule point {p} outside [0, 1]"))
    if sm.per_language_balance not in ("uniform", "natural", "temperature"):
        report.issues.append(Issue("error", "bad_sampling", f"{role}: per_language_balance {sm.per_language_balance!r} unknown"))
    if sm.per_language_balance == "temperature" and not sm.temperature:
        report.issues.append(Issue("error", "bad_sampling", f"{role}: temperature balancing needs sampling.temperature"))
    if sm.interpolation not in ("linear", "step"):
        report.issues.append(Issue("error", "bad_sampling", f"{role}: interpolation must be linear or step"))
    if role == "pretrain" and rs.plan is None:
        report.issues.append(Issue("warning", "no_plan", "pretrain: no plan reference; the byte budget is not recorded in the spec"))
    if role == "tokenizer_train_text" and "tokenizer_train_anchor" in spec.roles and sm.anchor_fraction is None and not sm.schedule:
        report.issues.append(Issue("error", "bad_sampling", "tokenizer_train_text: an anchor role exists but sampling has no anchor_fraction/schedule"))


def _langs_intersect(a: frozenset[str] | None, b: frozenset[str] | None) -> frozenset[str] | None:
    """Return the shared languages, treating None as a wildcard."""
    if a is None:
        return b
    if b is None:
        return a
    return a & b


def _conflict(a: Claim, b: Claim) -> str | None:
    if a.family != b.family:
        return None
    shared = _langs_intersect(a.langs, b.langs)
    if shared is not None and not shared:
        return None
    who = "any language" if shared is None else f"{len(shared)} language(s) e.g. {sorted(shared)[:4]}"
    if a.kind == "split":
        if a.hf_split == b.hf_split:
            return f"{a.describe()} and {b.describe()} read the same split {a.hf_split!r} of {a.source} ({who})"
        return None
    if a.start < b.stop and b.start < a.stop:
        return f"{a.describe()} and {b.describe()} overlap in document positions ({who})"
    return None


def validate(spec: DataSpec, content_check: Callable[[Claim, Claim], list[str]] | None = None) -> ValidationReport:
    """Run structural, disjointness and content-overlap checks and return the report."""
    report = ValidationReport(spec.name)
    for role in spec.roles:
        _check_role(spec, role, report)
    if report.errors:  # claims are meaningless over malformed parts
        return report
    claims = {r: _claims(spec, r, report) for r in spec.roles}
    seen: set[frozenset[tuple[str, str]]] = set()
    for ra, rb in _PAIRS:
        for a, b in product(claims.get(ra, []), claims.get(rb, [])):
            key = frozenset({(a.role, a.part), (b.role, b.part)})
            if key in seen:
                continue
            seen.add(key)
            msg = _conflict(a, b)
            if msg:
                report.issues.append(Issue("error", "overlap", f"{ra} vs {rb}: {msg}"))
            elif a.family != b.family and a.family in _PARALLEL_FAMILIES and b.family in _PARALLEL_FAMILIES and (
                    a.kind == b.kind == "split") and _langs_intersect(a.langs, b.langs) != frozenset():
                found = content_check(a, b) if content_check else None
                if found:
                    report.issues.extend(Issue("error", "content_overlap", f"{a.describe()} vs {b.describe()}: {m}") for m in found)
                elif content_check is None:
                    report.issues.append(Issue(
                        "warning", "content_overlap_unchecked",
                        f"{a.describe()} vs {b.describe()}: different corpora, sentence-level overlap not checked (pass content_check)"))
    return report


# --- content-overlap hook

_WS = re.compile(r"\s+")


def content_key(text: str) -> str:
    """Return the NFKC, casefolded, whitespace-collapsed form compared across corpora."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def content_overlap(a_texts: Iterable[str], b_texts: Iterable[str]) -> list[str]:
    """Return the first few normalised texts present in both collections."""
    a = {content_key(t) for t in a_texts}
    return sorted(a & {content_key(t) for t in b_texts})


def make_content_checker(
    text_provider: Callable[[str, str | None, frozenset[str] | None], Mapping[str, Iterable[str]]],
    min_chars: int = 20,
) -> Callable[[Claim, Claim], list[str]]:
    """Build a content_check from a `text_provider(source, hf_split, langs) -> {lang: texts}`, injected so tests run offline."""

    def check(a: Claim, b: Claim) -> list[str]:
        langs = _langs_intersect(a.langs, b.langs)
        ta, tb = text_provider(a.source, a.hf_split, langs), text_provider(b.source, b.hf_split, langs)
        out = []
        for lang in sorted(set(ta) & set(tb)):
            shared = [t for t in content_overlap(ta[lang], tb[lang]) if len(t) >= min_chars]
            if shared:
                out.append(f"{len(shared)} identical text(s) in {lang!r}, e.g. {shared[0][:60]!r}")
        return out

    return check
