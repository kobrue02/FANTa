"""Data spec dataclasses and YAML (de)serialisation that rejects unknown keys."""

import hashlib
import json
import os
from dataclasses import dataclass, field, fields
from typing import Any

import yaml

ROLES = (
    "tokenizer_train_text", "tokenizer_train_anchor", "vocab_harvest", "tokenizer_eval", "tuning_dev", "pretrain", "heldout",
)
SCHEMA_VERSION = 1


class SpecError(ValueError):
    """Raised for a malformed or inconsistent spec."""


@dataclass(frozen=True)
class Caps:
    docs_per_language: int | None = None
    bytes_per_language: int | None = None
    max_doc_bytes: int | None = None  # Truncation per document in UTF-8 bytes.
    max_groups: int | None = None  # Total cap over the whole part.
    plan_fraction: float | None = None  # Share of the pretrain plan's per-language byte budget.
    min_bytes_per_language: int | None = None  # Floor under plan_fraction for small languages.


@dataclass(frozen=True)
class SplitPolicy:
    """HF split name and, for stream sources, a half-open document position range (stop None = open)."""

    hf_split: str | None = None
    start: int | None = None
    stop: int | None = None

    def bounds(self) -> tuple[int, int | None]:
        return (self.start or 0, self.stop)


@dataclass(frozen=True)
class CorpusDef:
    source: str
    config: str | None = None  # HF config or pair, for sources that need one.
    notes: str = ""


@dataclass(frozen=True)
class Part:
    """One slice of a role; `ref_role` makes it an alias for all parts of another role."""

    name: str
    corpus: str | None = None
    languages: "tuple[str, ...] | str" = "@all"
    split: SplitPolicy = field(default_factory=SplitPolicy)
    caps: Caps = field(default_factory=Caps)
    share: float | None = None  # Relative weight inside the role.
    ref_role: str | None = None


@dataclass(frozen=True)
class SchedulePoint:
    progress: float  # Fraction of training in [0, 1].
    anchor_fraction: float


@dataclass(frozen=True)
class Sampling:
    """Per-step mix of parallel anchor groups and mix text.

    Args:
        anchor_fraction: anchor share of each step, overridden by `schedule` when set.
        per_language_balance: "uniform", "natural" (pool size) or "temperature" (pool ** (1/temperature)).
    """

    anchor_fraction: float | None = None
    per_language_balance: str = "uniform"
    temperature: float | None = None
    schedule: tuple[SchedulePoint, ...] = ()
    interpolation: str = "linear"  # "linear" or "step"

    def anchor_fraction_at(self, progress: float) -> float | None:
        """Return the anchor share at `progress` from the schedule or the constant."""
        progress = min(max(progress, 0.0), 1.0)
        if not self.schedule:
            return self.anchor_fraction
        pts = sorted(self.schedule, key=lambda p: p.progress)
        if progress <= pts[0].progress:
            return pts[0].anchor_fraction
        for a, b in zip(pts, pts[1:]):
            if progress <= b.progress:
                if self.interpolation == "step" or b.progress == a.progress:
                    return a.anchor_fraction
                w = (progress - a.progress) / (b.progress - a.progress)
                return a.anchor_fraction * (1 - w) + b.anchor_fraction * w
        return pts[-1].anchor_fraction


@dataclass(frozen=True)
class PlanRef:
    path: str  # A scripts.mix.plan JSON; ${VAR} is expanded when read.
    tag: str = ""


@dataclass(frozen=True)
class RoleSpec:
    parts: tuple[Part, ...] = ()
    seed: int = 0
    caps: Caps = field(default_factory=Caps)  # Role-wide defaults that part caps override field by field.
    sampling: Sampling = field(default_factory=Sampling)
    plan: PlanRef | None = None
    description: str = ""


@dataclass(frozen=True)
class DataSpec:
    name: str
    corpora: dict[str, CorpusDef]
    roles: dict[str, RoleSpec]
    version: int = 1
    description: str = ""
    schema_version: int = SCHEMA_VERSION

    def role(self, role: str) -> RoleSpec:
        if role not in self.roles:
            raise SpecError(f"spec {self.name!r} has no role {role!r}; it defines {sorted(self.roles)}")
        return self.roles[role]

    def resolved_parts(self, role: str, _seen: tuple[str, ...] = ()) -> list[tuple[str, Part]]:
        """Return (owning role, part) pairs with ref_role aliases expanded."""
        if role in _seen:
            raise SpecError(f"ref_role cycle: {' -> '.join(_seen + (role,))}")
        out: list[tuple[str, Part]] = []
        for part in self.role(role).parts:
            if part.ref_role:
                out.extend(self.resolved_parts(part.ref_role, _seen + (role,)))
            else:
                out.append((role, part))
        return out

    def effective_caps(self, role: str, part: Part) -> Caps:
        """Return the part's caps with unset fields filled from the role."""
        base = self.role(role).caps
        return Caps(**{f.name: getattr(part.caps, f.name) if getattr(part.caps, f.name) is not None else getattr(base, f.name)
                       for f in fields(Caps)})

    def training_mix_at(self, progress: float) -> dict[str, float]:
        """Return the anchor and text shares at a training `progress`."""
        f = self.role("tokenizer_train_text").sampling.anchor_fraction_at(progress)
        if f is None:
            raise SpecError("tokenizer_train_text.sampling has no anchor_fraction or schedule")
        return {"anchor": f, "text": 1.0 - f}

    def spec_hash(self) -> str:
        return spec_hash(self)


# --- dict <-> dataclass


def _strict(d: Any, cls: type, where: str, extra: tuple[str, ...] = ()) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise SpecError(f"{where}: expected a mapping, got {type(d).__name__}")
    allowed = {f.name for f in fields(cls)} | set(extra)
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise SpecError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")
    return dict(d)


def _caps(d: Any, where: str) -> Caps:
    return Caps(**_strict(d or {}, Caps, where))


def _languages(v: Any, where: str) -> "tuple[str, ...] | str":
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return tuple(str(x) for x in v)
    raise SpecError(f"{where}.languages: expected a list or an '@...' string, got {v!r}")


def _part(d: Any, where: str) -> Part:
    d = _strict(d, Part, where)
    if "name" not in d:
        raise SpecError(f"{where}: a part needs a name")
    return Part(
        name=d["name"], corpus=d.get("corpus"), languages=_languages(d.get("languages", "@all"), where),
        split=SplitPolicy(**_strict(d.get("split") or {}, SplitPolicy, f"{where}.split")),
        caps=_caps(d.get("caps"), f"{where}.caps"), share=d.get("share"), ref_role=d.get("ref_role"),
    )


def _sampling(d: Any, where: str) -> Sampling:
    d = _strict(d or {}, Sampling, where)
    sched = tuple(SchedulePoint(**_strict(p, SchedulePoint, f"{where}.schedule[{i}]")) for i, p in enumerate(d.pop("schedule", None) or ()))
    return Sampling(schedule=sched, **d)


def _role(d: Any, where: str) -> RoleSpec:
    d = _strict(d, RoleSpec, where)
    plan = d.get("plan")
    return RoleSpec(
        parts=tuple(_part(p, f"{where}.parts[{i}]") for i, p in enumerate(d.get("parts") or ())),
        seed=int(d.get("seed", 0)), caps=_caps(d.get("caps"), f"{where}.caps"),
        sampling=_sampling(d.get("sampling"), f"{where}.sampling"),
        plan=PlanRef(**_strict(plan, PlanRef, f"{where}.plan")) if plan else None,
        description=d.get("description", ""),
    )


def spec_from_dict(d: dict[str, Any]) -> DataSpec:
    d = _strict(d, DataSpec, "spec")
    for need in ("name", "corpora", "roles"):
        if need not in d:
            raise SpecError(f"spec: missing required key {need!r}")
    unknown_roles = sorted(set(d["roles"]) - set(ROLES))
    if unknown_roles:
        raise SpecError(f"spec.roles: unknown role(s) {unknown_roles}; roles are {list(ROLES)}")
    return DataSpec(
        name=d["name"], version=int(d.get("version", 1)), description=d.get("description", ""),
        schema_version=int(d.get("schema_version", SCHEMA_VERSION)),
        corpora={n: CorpusDef(**_strict(c, CorpusDef, f"spec.corpora.{n}")) for n, c in d["corpora"].items()},
        roles={r: _role(v, f"spec.roles.{r}") for r, v in d["roles"].items()},
    )


def _drop_defaults(obj: Any) -> Any:
    """Drop None and empty values so the hash stays stable when optional fields are added."""
    if isinstance(obj, dict):
        return {k: v for k, v in ((k, _drop_defaults(v)) for k, v in obj.items()) if v not in (None, "", {}, [])}
    if isinstance(obj, (list, tuple)):
        return [_drop_defaults(v) for v in obj]
    return obj


def _plain(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def spec_to_dict(spec: DataSpec, include_description: bool = True) -> dict[str, Any]:
    d = _drop_defaults(_plain(spec))
    d.pop("schema_version", None)
    d["schema_version"] = spec.schema_version
    if not include_description:
        d.pop("description", None)
        for r in d.get("roles", {}).values():
            r.pop("description", None)
        for c in d.get("corpora", {}).values():
            c.pop("notes", None)
    return d


def spec_hash(spec: DataSpec) -> str:
    """Return the sha256 of the canonical JSON without descriptions and notes."""
    blob = json.dumps(spec_to_dict(spec, include_description=False), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_spec(path: str) -> DataSpec:
    with open(os.path.expandvars(path)) as f:
        return spec_from_dict(yaml.safe_load(f))


def dump_spec(spec: DataSpec, path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(spec_to_dict(spec), f, sort_keys=False, width=120)
