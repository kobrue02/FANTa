"""Load a spec role as items with canonical language keys and deterministic positions."""

import argparse
import itertools
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from common.utils import bytes_utils
from common.data.sources import corpora, oldi_data
from common.data.languages import lang_codes
from common.data.mix.definition import SOURCE_OF_DATASET
from common.data.spec import catalog, heldout
from common.data.spec.schema import DataSpec, Part, SpecError, load_spec, spec_hash
from common.data.spec.checks import validate
from common.data.sources import streams as data_streams

StreamFactory = Callable[[str, str], Iterator[Mapping[str, Any]]]  # (source, canonical lang) -> raw groups
GroupLoader = Callable[[str, str | None], Iterable[Mapping[str, Any]]]  # (source, hf_split) -> raw groups


@dataclass(frozen=True)
class Item:
    """One loaded group {canonical lang: text}.

    Args:
        position: index in the source's per-language stream, or in the group list for split sources.
        lang: set only for single-language documents.
    """

    role: str
    part: str
    source: str
    position: int
    group: dict[str, Any]
    lang: str | None = None


@dataclass
class LoadReport:
    role: str
    spec_hash: str
    items: dict[str, int] = field(default_factory=dict)
    languages: dict[str, dict[str, int]] = field(default_factory=dict)  # part -> {lang: items}
    bytes: dict[str, dict[str, int]] = field(default_factory=dict)  # part -> {lang: UTF-8 bytes}
    ranges: dict[str, dict[str, list[int]]] = field(default_factory=dict)  # part -> {lang: [first, last+1] position read}
    normalization: dict[str, dict] = field(default_factory=dict)  # part -> NormalizationReport.to_dict()
    truncated: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("role", "spec_hash", "items", "languages", "bytes", "ranges", "normalization", "truncated")}


@dataclass
class RoleData:
    items: list[Item]
    report: LoadReport

    def groups(self) -> list[dict[str, Any]]:
        return [it.group for it in self.items]

    def by_language(self) -> dict[str, list[Item]]:
        out: dict[str, list[Item]] = {}
        for it in self.items:
            for lang in it.group:
                out.setdefault(lang, []).append(it)
        return out


def _opus100_pair_stream(lang: str) -> Iterator[Mapping[str, Any]]:
    """Stream one OPUS-100 pair with {} for incomplete rows, so position equals the raw row index."""
    import datasets as hf_datasets

    pair = "-".join(sorted([lang, "en"]))
    for row in hf_datasets.load_dataset(corpora.OPUS100_REPO, name=pair, split="train", streaming=True):
        tr = row["translation"]
        yield {"en": tr["en"].strip(), lang: tr[lang].strip()} if tr.get("en") and tr.get(lang) else {}


def default_stream_factory(source: str, lang: str) -> Iterator[Mapping[str, Any]]:
    if source == "opus100":
        return _opus100_pair_stream(lang)
    return corpora.stream_groups(source, langs=[lang])


def default_group_loader(source: str, hf_split: str | None) -> Iterable[Mapping[str, Any]]:
    if source == "oldi_seed":
        return oldi_data.load_oldi_seed("all")
    if source == "flores_plus":
        return oldi_data.load_flores_plus(split=hf_split or "dev", langs="all")
    if source == "bouquet":
        return oldi_data.load_bouquet_dev("all") if hf_split == "dev" else oldi_data.load_bouquet_test("all")
    if source == "smol":
        return corpora.stream_groups("smol")
    raise KeyError(f"no group loader for {source!r}")


def plan_budgets(spec: DataSpec, role: str) -> dict[str, dict[str, int]]:
    """Return the role's plan JSON ({plan source: {lang: bytes}})."""
    ref = spec.role(role).plan
    if ref is None:
        raise SpecError(f"{role}: caps.plan_fraction needs the role's plan reference")
    path = os.path.expandvars(ref.path)
    if not os.path.exists(path):
        raise SpecError(f"{role}: plan file {path!r} not found (set the variables in {ref.path!r})")
    with open(path) as f:
        return json.load(f)["sources"]


def _part_languages(spec: DataSpec, part: Part, source: str, langs: Iterable[str] | None) -> tuple[str, ...] | None:
    wanted = catalog.expand_languages(part.languages, source)
    if langs is None:
        return wanted
    requested = tuple(langs)
    bad = [x for x in requested if lang_codes.normalize_key(x) != x]
    if bad:
        raise SpecError(f"langs {bad} are not canonical keys; run them through common.data.languages.lang_codes.normalize first")
    return requested if wanted is None else tuple(x for x in wanted if x in set(requested))


def _text_bytes(text: Any) -> int:
    return len(text.encode("utf-8")) if isinstance(text, str) else len(text)


def _stream_items(spec: DataSpec, role: str, part: Part, source: str, langs: tuple[str, ...], stream_factory: StreamFactory,
                  norm: lang_codes.Normalizer, report: LoadReport, budgets: dict[str, dict[str, int]] | None) -> dict[str, Iterator[Item]]:
    caps = spec.effective_caps(role, part)
    start, stop = part.split.bounds()
    plan_source = SOURCE_OF_DATASET.get(source, source)

    def per_language(lang: str) -> Iterator[Item]:
        byte_cap = caps.bytes_per_language
        if caps.plan_fraction is not None:
            planned = (budgets or {}).get(plan_source, {}).get(lang)
            if planned is None:
                return
            byte_cap = max(int(planned * caps.plan_fraction), caps.min_bytes_per_language or 0)
        taken = total = 0
        first = last = None
        for pos, raw in enumerate(itertools.islice(stream_factory(source, lang), start, stop), start=start):
            if not raw:
                continue  # Position counted, row unusable.
            group = norm.group(raw)
            if lang not in group:
                continue
            text = group[lang]
            if caps.max_doc_bytes and isinstance(text, str):
                text, cut = bytes_utils.truncate_to_max_bytes(text, caps.max_doc_bytes)
                report.truncated[part.name] = report.truncated.get(part.name, 0) + int(cut)
                group = {**group, lang: text}
            first = pos if first is None else first
            last = pos + 1
            taken += 1
            total += _text_bytes(text)
            report.ranges.setdefault(part.name, {})[lang] = [first, last]
            yield Item(role, part.name, source, pos, group, lang)
            if (caps.docs_per_language and taken >= caps.docs_per_language) or (byte_cap and total >= byte_cap):
                return

    return {lang: per_language(lang) for lang in langs}


def _split_items(spec: DataSpec, role: str, part: Part, source: str, langs: tuple[str, ...] | None, group_loader: GroupLoader,
                 norm: lang_codes.Normalizer, min_langs: int) -> Iterator[Item]:
    caps = spec.effective_caps(role, part)
    start, stop = part.split.bounds()
    allowed = None if langs is None else set(langs)
    per_lang_n: dict[str, int] = {}
    per_lang_bytes: dict[str, int] = {}
    produced = 0
    for pos, raw in enumerate(itertools.islice(group_loader(source, part.split.hf_split), start, stop), start=start):
        group = {k: v for k, v in norm.group(raw).items() if allowed is None or k in allowed}
        if caps.docs_per_language:
            group = {k: v for k, v in group.items() if per_lang_n.get(k, 0) < caps.docs_per_language}
        if caps.bytes_per_language:
            group = {k: v for k, v in group.items() if per_lang_bytes.get(k, 0) < caps.bytes_per_language}
        if len(group) < min_langs:
            continue
        if caps.max_doc_bytes:
            group = {k: (bytes_utils.truncate_to_max_bytes(v, caps.max_doc_bytes)[0] if isinstance(v, str) else v) for k, v in group.items()}
        for k, v in group.items():
            per_lang_n[k] = per_lang_n.get(k, 0) + 1
            per_lang_bytes[k] = per_lang_bytes.get(k, 0) + _text_bytes(v)
        yield Item(role, part.name, source, pos, group, next(iter(group)) if len(group) == 1 else None)
        produced += 1
        if caps.max_groups and produced >= caps.max_groups:
            return


def iter_role(
    spec: DataSpec,
    role: str,
    langs: Iterable[str] | None = None,
    *,
    order: str = "interleaved",
    min_langs: int | None = None,
    stream_factory: StreamFactory | None = None,
    group_loader: GroupLoader | None = None,
    report: LoadReport | None = None,
    validate_spec: bool = True,
) -> Iterator[Item]:
    """Yield the items of `role` in part order, after validating the spec.

    Args:
        langs: restrict to these canonical keys.
        order: "interleaved" across languages or "by_language".
        min_langs: defaults to 2 for anchor groups, else 1.
    """
    if validate_spec:
        validate(spec).raise_if_errors()
    report = report if report is not None else LoadReport(role, spec_hash(spec))
    stream_factory = stream_factory or default_stream_factory
    group_loader = group_loader or default_group_loader
    min_langs = min_langs if min_langs is not None else (2 if role == "tokenizer_train_anchor" else 1)
    budgets: dict[str, dict[str, int]] | None = None
    for owner, part in spec.resolved_parts(role):
        source = spec.corpora[part.corpus].source  # type: ignore[index]
        info = catalog.source_info(source)
        part_langs = _part_languages(spec, part, source, langs)
        norm = lang_codes.Normalizer(None if info.kind == "stream" else info.hint, keep_extension=part_langs is None)
        if info.kind == "stream":
            if part_langs is None:
                raise SpecError(f"{owner}.{part.name}: a stream source needs explicit languages (use '@mix...' or a list)")
            if spec.effective_caps(owner, part).plan_fraction is not None and budgets is None:
                budgets = plan_budgets(spec, owner)
            streams = _stream_items(spec, owner, part, source, part_langs, stream_factory, norm, report, budgets)
            from_streams = (data_streams.interleave_by_language(streams) if order == "interleaved"
                            else itertools.chain.from_iterable(streams[k] for k in sorted(streams)))
            gen: Iterator[Item] = from_streams
            cap = spec.effective_caps(owner, part).max_groups
            if cap:
                gen = itertools.islice(gen, cap)
        else:
            gen = _split_items(spec, owner, part, source, part_langs, group_loader, norm, min_langs)
        for item in gen:
            report.items[part.name] = report.items.get(part.name, 0) + 1
            for lang, text in item.group.items():
                report.languages.setdefault(part.name, {})[lang] = report.languages.setdefault(part.name, {}).get(lang, 0) + 1
                report.bytes.setdefault(part.name, {})[lang] = report.bytes.setdefault(part.name, {}).get(lang, 0) + _text_bytes(text)
            yield item
        report.normalization[part.name] = norm.report.to_dict()


def load_role(spec: DataSpec, role: str, langs: Iterable[str] | None = None, **kwargs: Any) -> RoleData:
    """Materialise `iter_role` as RoleData."""
    report = LoadReport(role, spec_hash(spec))
    items = list(iter_role(spec, role, langs, report=report, **kwargs))
    return RoleData(items, report)


def role_ranges(spec: DataSpec, role: str, source: str | None = None) -> dict[str, dict[str, heldout.StreamRange]]:
    """Return {part: {lang: StreamRange}} that the spec allows for the stream parts of `role`."""
    out: dict[str, dict[str, heldout.StreamRange]] = {}
    for owner, part in spec.resolved_parts(role):
        src = spec.corpora[part.corpus].source  # type: ignore[index]
        if catalog.source_info(src).kind != "stream" or (source and src != source):
            continue
        langs = catalog.expand_languages(part.languages, src) or ()
        start, stop = part.split.bounds()
        out[part.name] = {lang: heldout.StreamRange(start, stop) for lang in langs}
    return out


def skip_json_for_role(spec: DataSpec, role: str, source: str) -> dict[str, Any]:
    """Build the --skip-docs-from record that starts a role's prep at its spec'd positions."""
    starts = {lang: r.start for per in role_ranges(spec, role, source).values() for lang, r in per.items()}
    return heldout.skip_json_payload(starts)


def describe(spec: DataSpec) -> str:
    lines = [f"spec {spec.name!r} v{spec.version} hash {spec_hash(spec)[:16]}"]
    for role in spec.roles:
        rs = spec.role(role)
        lines.append(f"[{role}] seed={rs.seed}" + (f" plan={rs.plan.path}" if rs.plan else ""))
        for owner, p in spec.resolved_parts(role):
            src = spec.corpora[p.corpus].source  # type: ignore[index]
            langs = p.languages if isinstance(p.languages, str) else f"{len(p.languages)} languages"
            s = p.split
            lines.append(f"    {owner}.{p.name}: {src} {langs} split={s.hf_split} range=[{s.start}, {s.stop}) caps={spec.effective_caps(owner, p)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["validate", "hash", "describe", "skip-json"])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--role", default=None)
    ap.add_argument("--source", default=None, help="skip-json only, e.g. fineweb2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    spec = load_spec(args.spec)
    if args.action == "hash":
        print(spec_hash(spec))
    elif args.action == "describe":
        print(describe(spec))
    elif args.action == "validate":
        report = validate(spec)
        print(report.render())
        raise SystemExit(0 if report.ok else 1)
    else:
        if not (args.role and args.source and args.out):
            raise SystemExit("skip-json needs --role, --source and --out")
        with open(args.out, "w") as f:
            json.dump(skip_json_for_role(spec, args.role, args.source), f)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
