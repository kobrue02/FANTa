"""Spec-driven data for FANTA: mix text for CE and parallel anchor groups for the fairness and rate terms."""

import argparse
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from common.utils import run_info
from common.data.languages import lang_codes
from common.eval import parity
from systems.tokenization.fanta import model as fanta_model
from systems.tokenization.fanta import morph_loss

TEXT_ROLE, ANCHOR_ROLE, DEV_ROLE = "tokenizer_train_text", "tokenizer_train_anchor", "tuning_dev"
DEFAULT_MIN_ANCHOR_GROUPS = 20  # min anchor groups shared with the anchor language
_TEXT_PREFIX = "\x00text:"  # row-key prefix of text rows, so they never match a fairness key


@dataclass
class SpecOptions:
    """Spec-path options, kept out of FantaConfig so that old checkpoints and configs are unchanged."""

    data_spec: str = ""
    step_sequences: int = 192  # sequences per step (anchor plus text)
    anchor_batch_size: int = 0  # >0 fixes the anchor sequences per step
    text_batch_size: int = 0  # >0 fixes the text sequences per step
    eval_every_steps: int = 0  # 0 = one pass over the anchor groups
    fairness_extra_langs: str = ""  # comma-separated extra keys allowed in fairness and rate
    result_json: str = ""  # "" = <output_dir without .pt>.result.json
    fairness_all_anchor_langs: bool = False  # all anchor languages with enough groups join fairness and rate
    fairness_min_anchor_groups: int = DEFAULT_MIN_ANCHOR_GROUPS  # minimum groups for a language to join
    rate_anchor_on_text: bool = False  # also apply the rate anchor to mix-text rows
    spec_cache_dir: str = ""  # "" = load the roles directly
    spec_cache_fallback: bool = False  # load directly if the cache is missing or outdated


def add_spec_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-spec", type=str, default="", help="DataSpec YAML (required).")
    parser.add_argument("--step-sequences", type=int, default=SpecOptions.step_sequences, help="Sequences per step.")
    parser.add_argument("--eval-every-steps", type=int, default=0, help="tuning_dev eval interval (0: one anchor pass).")
    parser.add_argument("--fairness-all-anchor-langs", action=argparse.BooleanOptionalAction, default=False,
                        help="Apply the fairness and rate terms to every anchor language with enough paired groups.")
    parser.add_argument("--rate-anchor-on-text", action=argparse.BooleanOptionalAction, default=False,
                        help="Apply the per-language rate anchor to the mix-text rows too.")
    parser.add_argument("--spec-cache-dir", type=str, default=os.environ.get("SPEC_CACHE_DIR", ""),
                        help="Spec role cache (default: env SPEC_CACHE_DIR; empty: load directly).")
    parser.add_argument("--spec-cache-fallback", action="store_true",
                        help="Load a missing or outdated role cache directly instead of failing.")


def options_from_args(args: argparse.Namespace) -> SpecOptions:
    opts = SpecOptions(**{k: getattr(args, k) for k in SpecOptions.__dataclass_fields__ if hasattr(args, k)})
    if not isinstance(opts.fairness_all_anchor_langs, bool):  # a YAML value like "yes" or 1 would otherwise pass
        raise ValueError(f"fairness_all_anchor_langs must be true or false, got {opts.fairness_all_anchor_langs!r}")
    if opts.fairness_min_anchor_groups < 1:
        raise ValueError(f"fairness_min_anchor_groups must be >= 1, got {opts.fairness_min_anchor_groups}")
    if not isinstance(opts.rate_anchor_on_text, bool):
        raise ValueError(f"rate_anchor_on_text must be true or false, got {opts.rate_anchor_on_text!r}")
    return opts


def compose_counts(f: float, step_sequences: int, anchor_override: int = 0, text_override: int = 0) -> tuple[int, int]:
    """Returns (anchor sequences, text sequences) for a given anchor fraction."""
    if anchor_override and text_override:
        return anchor_override, text_override
    if anchor_override:
        if f <= 0:
            raise ValueError("anchor_batch_size set but the anchor fraction is 0 (text count undefined)")
        return anchor_override, (0 if f >= 1 else round(anchor_override * (1 - f) / f))
    if text_override:
        if f >= 1:
            raise ValueError("text_batch_size set but the anchor fraction is 1 (anchor count undefined)")
        return (0 if f <= 0 else round(text_override * f / (1 - f))), text_override
    a = round(f * step_sequences)
    return a, step_sequences - a


@dataclass
class FairnessPolicy:
    """Decides which anchor languages enter the fairness and rate terms."""

    keys: frozenset[str]
    excluded: dict[str, str]  # key -> reason
    all_anchor_langs: bool = False
    min_anchor_groups: int = 0
    excluded_no_target: dict[str, str] = field(default_factory=dict)  # key -> why it has no rate target

    @classmethod
    def build(cls, anchor_keys: set[str], allow: set[str] = frozenset()) -> "FairnessPolicy":  # type: ignore[assignment]
        keys, excluded = set(), {}
        for k in sorted(anchor_keys):
            res = lang_codes.normalize(k)
            if k in allow or (res.ok and res.canonical == k and res.in_mix):
                keys.add(k)
            else:
                excluded[k] = res.status if res.ok else f"unresolved:{res.status}"
        return cls(frozenset(keys), excluded)

    def with_all_anchor_langs(self, anchor_groups: Any, anchor_lang: str, min_groups: int) -> "FairnessPolicy":
        """Adds every anchor language with at least min_groups groups shared with anchor_lang."""
        from common.eval import parity

        paired: dict[str, int] = {}
        for g in anchor_groups:
            if parity._find_anchor_key(g, anchor_lang):
                for k in g:
                    paired[k] = paired.get(k, 0) + 1
        seen = {k for g in anchor_groups for k in g}
        keys = set(self.keys) | {k for k in seen if paired.get(k, 0) >= min_groups}
        no_target = {k: f"no_target: {paired.get(k, 0)} anchor groups with {anchor_lang!r} < {min_groups}" for k in sorted(seen - keys)}
        excluded = {k: no_target.get(k, r) for k, r in self.excluded.items() if k not in keys}
        excluded.update({k: r for k, r in no_target.items() if k not in excluded})
        return FairnessPolicy(frozenset(keys), excluded, True, min_groups, no_target)

    def to_dict(self) -> dict[str, Any]:
        out = {"fairness_keys": sorted(self.keys), "excluded_keys": dict(self.excluded)}
        if self.all_anchor_langs:  # Omitted when off, so v1 provenance is unchanged.
            out.update(fairness_all_anchor_langs=True, fairness_min_anchor_groups=self.min_anchor_groups,
                       fairness_excluded_no_target=dict(self.excluded_no_target), num_fairness_keys=len(self.keys))
        return out


def anchor_part_shares(spec) -> dict[str, float]:
    """Returns the normalized share of each anchor part, or {} without shares."""
    parts = [p for _, p in spec.resolved_parts(ANCHOR_ROLE)]
    given = [p.share for p in parts if p.share is not None]
    if not given:
        return {}
    if len(given) != len(parts):
        raise ValueError(f"{ANCHOR_ROLE}: shares are all-or-none; missing on {[p.name for p in parts if p.share is None]}")
    if any(g <= 0 for g in given):
        raise ValueError(f"{ANCHOR_ROLE}: every part share must be positive")
    total = sum(given)
    return {p.name: p.share / total for p in parts}  # type: ignore[operator]


def explicit_anchor_languages(spec) -> set[str]:
    """Returns the languages listed explicitly in the anchor role."""
    out: set[str] = set()
    for _, part in spec.resolved_parts(ANCHOR_ROLE):
        if not isinstance(part.languages, str):
            out.update(part.languages)
    return out


def anchor_targets(anchor_groups: list[dict], cfg, fairness_keys: frozenset[str]) -> tuple[dict[str, float], dict[str, Any]]:
    """Computes the rate target of each fairness language from the anchor groups only."""
    ratios, anchor = parity.compute_lang_parity_ratios(anchor_groups, cfg.anchor_lang)  # type: ignore[arg-type]
    paired = {k for g in anchor_groups if parity._find_anchor_key(g, cfg.anchor_lang) for k in g}
    targets = {
        k: max(cfg.target_rate_floor, min(cfg.target_rate_ceiling, cfg.target_rate_anchor * r))
        for k, r in ratios.items() if k in fairness_keys
    }
    unpaired = sorted(k for k in targets if k not in paired)
    return targets, {"anchor_requested": cfg.anchor_lang, "anchor_used": anchor, "unpaired_keys": unpaired}


def fairness_terms(
    langs: list[str], is_anchor: list[bool], lengths: torch.Tensor, output: Any, fairness_keys: frozenset[str],
    target_rate_by_lang: Mapping[str, float], rate_on_text: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Returns (Gini, rate-anchor loss, per-language rates) over the anchor rows."""
    keys = [k if a else _TEXT_PREFIX + k for k, a in zip(langs, is_anchor)]
    rates = fanta_model.per_lang_compression_rate(keys, lengths, output)
    used = {k: v for k, v in rates.items() if k in fairness_keys}
    rate_rates, rate_targets = used, dict(target_rate_by_lang)
    if rate_on_text:
        text = {k: v for k, v in rates.items() if k.startswith(_TEXT_PREFIX) and k[len(_TEXT_PREFIX):] in target_rate_by_lang
                and k[len(_TEXT_PREFIX):] in fairness_keys}
        rate_rates = {**used, **text}
        rate_targets.update({k: target_rate_by_lang[k[len(_TEXT_PREFIX):]] for k in text})
    if not used and not (rate_on_text and rate_rates):
        zero = output.mu.sum() * 0.0
        return zero, zero, {}
    gini = fanta_model.differentiable_gini(torch.stack(list(used.values()))) if used else output.mu.sum() * 0.0
    return gini, fanta_model.rate_anchor_loss(rate_rates, rate_targets), used


def domain_mean_rates(is_anchor: list[bool], lengths: torch.Tensor, output: Any) -> tuple[float, float]:
    """Mean rate of anchor rows and of text rows, for logging."""
    with torch.no_grad():
        rows = lengths.to(output.mu.dtype) / (output.mu.gather(1, (lengths - 1).clamp_min(0).unsqueeze(1)).squeeze(1) + 1 + 1e-6)
    flags = torch.tensor(is_anchor, dtype=torch.bool, device=rows.device)
    a = rows[flags].mean().item() if bool(flags.any()) else float("nan")
    t = rows[~flags].mean().item() if bool((~flags).any()) else float("nan")
    return a, t


@dataclass
class Batch:
    rows: list[tuple[str, Any, bool]]  # (language, text, is_anchor)
    anchor_fraction: float
    n_anchor: int
    n_text: int
    part_rows: dict[str, int] = field(default_factory=dict)  # anchor sequences per part, share mode only


class SpecBatchSampler:
    """Deterministic batch builder whose content depends only on seed and call order."""

    def __init__(self, spec, anchor_groups: list[dict], text_by_lang: dict[str, list[str]], opts: SpecOptions,
                 group_sample_size: int, seed: int, anchor_parts: list[str] | None = None) -> None:
        """Args:
            anchor_parts: part name of each anchor group.
        """
        self.spec, self.anchor_groups, self.text_by_lang = spec, anchor_groups, text_by_lang
        self.shares = anchor_part_shares(spec) if anchor_parts is not None else {}
        self.part_groups: dict[str, list[int]] = {}
        self._orders: dict[str, list[int]] = {}
        if self.shares:
            for i, name in enumerate(anchor_parts or []):
                self.part_groups.setdefault(name, []).append(i)
            self.share_parts = [n for n in self.shares if n in self.part_groups]  # a part that loaded nothing drops out
            if not self.share_parts:
                self.shares = {}
            else:
                w = []
                for n in self.share_parts:  # dividing by rows per group makes the sequence share equal the part share
                    widths = [min(group_sample_size or len(anchor_groups[i]), len(anchor_groups[i])) for i in self.part_groups[n]]
                    w.append(self.shares[n] / max(1.0, float(np.mean(widths))))
                self.part_p = np.array(w) / sum(w)
        self.opts, self.group_sample_size = opts, group_sample_size
        self.rng = np.random.default_rng(seed + 104729)
        self.text_langs = sorted(text_by_lang)
        sampling = spec.role(TEXT_ROLE).sampling
        sizes = np.array([len(text_by_lang[k]) for k in self.text_langs], dtype=float)
        if sampling.per_language_balance == "natural":
            w = sizes
        elif sampling.per_language_balance == "temperature":
            w = sizes ** (1.0 / (sampling.temperature or 1.0))
        else:
            w = np.ones_like(sizes)
        self.text_p = (w / w.sum()) if len(w) else w

    def counts_at(self, progress: float) -> tuple[float, int, int]:
        f = self.spec.training_mix_at(progress)["anchor"]
        a, t = compose_counts(f, self.opts.step_sequences, self.opts.anchor_batch_size, self.opts.text_batch_size)
        if not self.anchor_groups:
            a = 0
        if not self.text_langs:
            t = 0
        return f, a, t

    def groups_per_step(self, progress: float = 0.5) -> int:
        _, a, _ = self.counts_at(progress)
        sizes = [min(self.group_sample_size or len(g), len(g)) for g in self.anchor_groups] or [1]
        return max(1, math.ceil(a / max(1.0, float(np.mean(sizes)))))

    def sample(self, step: int, total_steps: int) -> Batch:
        f, n_a, n_t = self.counts_at(step / max(1, total_steps - 1))
        rows: list[tuple[str, Any, bool]] = []
        part_rows: dict[str, int] = {}
        if n_a and self.shares:
            while len(rows) < n_a:
                name = self.share_parts[int(self.rng.choice(len(self.share_parts), p=self.part_p))]
                if not self._orders.get(name):
                    idx = self.part_groups[name]
                    self._orders[name] = [idx[int(i)] for i in self.rng.permutation(len(idx))]
                group = self.anchor_groups[self._orders[name].pop()]
                langs = sorted(group)
                if self.group_sample_size and len(langs) > self.group_sample_size:
                    langs = [langs[i] for i in self.rng.choice(len(langs), size=self.group_sample_size, replace=False)]
                langs = langs[: n_a - len(rows)]
                rows.extend((k, group[k], True) for k in langs)
                part_rows[name] = part_rows.get(name, 0) + len(langs)
        elif n_a:
            order: list[int] = []
            while len(rows) < n_a:  # reshuffle and cycle when the pool is too small
                if not order:
                    order = [int(i) for i in self.rng.permutation(len(self.anchor_groups))]
                group = self.anchor_groups[order.pop()]
                langs = sorted(group)
                if self.group_sample_size and len(langs) > self.group_sample_size:
                    langs = [langs[i] for i in self.rng.choice(len(langs), size=self.group_sample_size, replace=False)]
                langs = langs[: n_a - len(rows)]
                rows.extend((k, group[k], True) for k in langs)
        if n_t:
            for li in self.rng.choice(len(self.text_langs), size=n_t, p=self.text_p):
                lang = self.text_langs[int(li)]
                pool = self.text_by_lang[lang]
                rows.append((lang, pool[int(self.rng.integers(len(pool)))], False))
        return Batch(rows, f, sum(r[2] for r in rows), sum(not r[2] for r in rows), part_rows)


def normalize_gold(
    gold: Mapping[str, dict], holdout_frac: float, holdout_langs: list[str],
) -> tuple[dict, dict, dict[str, Any]]:
    """Splits the gold on raw keys, then maps to canonical keys and removes held-out pairs from training."""
    norm = lang_codes.Normalizer(None)
    raw_held = []
    for h in holdout_langs:  # accept raw or canonical names
        matched = [k for k in gold if k == h or (norm.key(k) is not None and norm.key(k) == norm.key(h))]
        if not matched:
            raise ValueError(f"morph_holdout_langs entry {h!r} matches no gold language (have {sorted(gold)})")
        raw_held.extend(matched)
    raw_train, raw_eval = morph_loss.split_gold(gold, sorted(set(raw_held)))
    dropped = sorted(k for k in gold if norm.key(k) is None)

    def canon(d: Mapping[str, dict]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for raw in sorted(d):
            key = norm.key(raw)
            if key is not None:
                for w, v in d[raw].items():
                    out.setdefault(key, {}).setdefault(w, v)
        return out

    held, train = canon(raw_eval), canon(raw_train)
    if holdout_langs:
        train = {k: v for k, v in train.items() if k not in held}
    else:
        train = {k: {w: v for w, v in ws.items() if w not in held.get(k, {})} for k, ws in train.items()}
        train = {k: v for k, v in train.items() if v}
    morph_loss.assert_disjoint(train, held)
    protocol = {
        "mode": "language" if holdout_langs else "word", "holdout_frac": holdout_frac, "holdout_langs": list(holdout_langs),
        "train_langs": len(train), "heldout_langs": len(held), "train_words": sum(map(len, train.values())),
        "heldout_words": sum(map(len, held.values())), "heldout_digest": morph_loss.heldout_digest(held),
        "gold_keys_dropped": dropped, "gold_keys_merged": norm.report.merged(),
        "train_lang_keys": sorted(train), "heldout_lang_keys": sorted(held),
    }
    return train, held, protocol


@dataclass
class SpecData:
    """Everything the trainer needs from a spec."""

    spec: Any
    opts: SpecOptions
    anchor_groups: list[dict]
    text_by_lang: dict[str, list[str]]
    dev_groups: list[dict]
    policy: FairnessPolicy
    sampler: SpecBatchSampler
    reports: dict[str, dict] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)
    morph_protocol: dict[str, Any] | None = None
    data_cache: dict[str, Any] = field(default_factory=dict)  # empty for a direct load

    @property
    def spec_hash(self) -> str:
        return self.spec.spec_hash()

    def key_report(self) -> dict[str, Any]:
        return {**self.policy.to_dict(), "normalization": self.normalization}

    def lineage_compact(self) -> dict[str, Any]:
        return {role: {"items": sum(r["items"].values()), "parts": r["items"], "languages": len({k for p in r["languages"].values() for k in p})}
                for role, r in self.reports.items()}

    def provenance(self, cfg_dict: dict, run: Any = None) -> dict[str, Any]:
        """Returns the provenance record stored with checkpoints."""
        from common.wandb_utils import tracking

        return {
            "kind": "fanta", "spec": tracking.spec_summary(self.spec, TEXT_ROLE), "spec_hash": self.spec_hash,
            "git": run_info.git_info(), "config": cfg_dict, "spec_options": self.opts.__dict__, "lineage": self.reports,
            "keys": self.key_report(), "morph_protocol": self.morph_protocol, "slurm": run_info.slurm_info(),
            "wandb": run.wandb_info() if run is not None else None, "created_at": run_info.utc_now(),
            **({"data_cache": self.data_cache} if self.data_cache else {}),
        }


def build_spec_data(spec, opts: SpecOptions, group_sample_size: int, seed: int, loader_kwargs: dict | None = None,
                    load_dev: bool = True) -> SpecData:
    """Validates the spec and loads its three roles."""
    from common.data.spec import load_role, validate

    report = validate(spec)
    report.raise_if_errors()
    for w in report.warnings:
        print(f"[fanta] spec warning: {getattr(w, 'message', w)}")
    kw = {"validate_spec": False, **(loader_kwargs or {})}
    data_cache: dict[str, Any] = {}
    if opts.spec_cache_dir:
        from common.data.spec import cache as spec_cache

        data_cache = {"dir": os.path.expandvars(opts.spec_cache_dir), "spec_hash": spec.spec_hash(), "roles": {}, "fallback_used": []}

        def load(role: str):
            try:
                data = spec_cache.load_role_cached(spec, role, opts.spec_cache_dir, **{k: v for k, v in kw.items() if k in ("langs", "min_langs", "order")})
                data_cache["roles"][role] = data.cache_info
                return data
            except spec_cache.CacheError as e:
                if not opts.spec_cache_fallback:
                    raise
                print(f"[fanta] WARNING: {e}\n[fanta] WARNING: --spec-cache-fallback: loading {role} DIRECTLY from the network "
                      "(slow, can use >100 GB RAM for the text role)", flush=True)
                data_cache["fallback_used"].append(role)
                return load_role(spec, role, **kw)

        print(f"[fanta] spec cache {data_cache['dir']} (spec hash {data_cache['spec_hash'][:12]})", flush=True)
    else:
        def load(role: str):
            return load_role(spec, role, **kw)

    anchor = load(ANCHOR_ROLE)
    text = load(TEXT_ROLE)
    dev = load(DEV_ROLE) if load_dev else None
    if hasattr(text, "texts_by_language"):  # cached role with lazy texts
        text_by_lang = text.texts_by_language()
    else:
        text_by_lang = {}
        for item in text.items:
            for lang, doc in item.group.items():
                text_by_lang.setdefault(lang, []).append(doc if isinstance(doc, str) else doc.decode("utf-8", "replace"))
    anchor_groups = anchor.groups()
    anchor_keys = {k for g in anchor_groups for k in g}
    extra = {x for x in opts.fairness_extra_langs.split(",") if x}
    policy = FairnessPolicy.build(anchor_keys, explicit_anchor_languages(spec) | extra)
    norm = {role: data.report.normalization for role, data in (("anchor", anchor), ("text", text), ("dev", dev)) if data}
    reports = {r: d.report.to_dict() for r, d in ((ANCHOR_ROLE, anchor), (TEXT_ROLE, text), (DEV_ROLE, dev)) if d}
    anchor_parts = [it.part for it in anchor.items]
    sampler = SpecBatchSampler(spec, anchor_groups, text_by_lang, opts, group_sample_size, seed, anchor_parts)
    if sampler.shares:
        print(f"[fanta] anchor part shares: { {k: round(v, 3) for k, v in sampler.shares.items()} }; groups per part: "
              f"{ {k: len(v) for k, v in sampler.part_groups.items()} }")
    dev_groups = [dict(g) for g in dev.groups()] if dev and hasattr(dev, "texts_by_language") else (dev.groups() if dev else [])
    if opts.spec_cache_dir:
        from common.data.spec.cache import peak_rss_mb

        data_cache["peak_rss_mb_after_data_load"] = round(peak_rss_mb(), 1)
        print(f"[fanta] data loaded from spec cache: peak RSS so far {data_cache['peak_rss_mb_after_data_load']:.0f} MB", flush=True)
    return SpecData(spec, opts, anchor_groups, text_by_lang, dev_groups, policy, sampler, reports, norm, data_cache=data_cache)


def write_training_result(sd: SpecData, trainer: Any, cfg: Any, vocab_json: str | None) -> str:
    """Writes the training result JSON with provenance."""
    from common.wandb_utils import tracking

    path = sd.opts.result_json or (cfg.output_dir[:-3] if cfg.output_dir.endswith(".pt") else cfg.output_dir) + ".result.json"
    extra = {"training_data": sd.lineage_compact(), "spec_hash": sd.spec_hash,
             "other_roles": {r: tracking.spec_summary(sd.spec, r) for r in (ANCHOR_ROLE, DEV_ROLE)},
             **({"data_cache": sd.data_cache} if sd.data_cache else {})}
    prov = tracking.result_provenance(sd.spec, TEXT_ROLE, checkpoint=cfg.output_dir, vocab_json=vocab_json, run=trainer.run, extra=extra)
    tracking.write_result_json(path, {"kind": "fanta_training", "run_name": cfg.run_name, **trainer.summary}, prov, trainer.run)
    print(f"[fanta] wrote training result {path}")
    return path
