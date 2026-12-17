"""Deterministic W&B run names, tags, notes and groups (scheme in README.md)."""

import hashlib
import re
from collections.abc import Mapping
from typing import Any

MAX_NAME_LEN = 100  # W&B accepts 128; leave room for suffixes added by tools.
KINDS = {
    "seg": "FANTA segmenter training", "bpe": "BPE tokenizer training", "parity": "parity-BPE training", "superbpe": "SuperBPE training",
    "manta": "MANTA training", "harvest": "FANTA vocab harvest", "prep": "pretraining data prep",
    "merge": "shard merge", "heldout": "held-out shard prep", "oovshare": "OOV-share eval", "tokeval": "tokenizer eval",
    "dec": "decoder pretraining", "oovdec": "OOV decoder pretraining", "bpb": "bits-per-byte eval", "lmeval": "lm-eval harness",
    "sib": "SIB-200 eval", "gen": "generation samples",
    "analysis": "analysis", "sweep": "sweep trial",
}
TRACKING_KIND = {
    "fanta": "seg", "bpe": "bpe", "parity_bpe": "parity", "superbpe": "superbpe", "manta": "manta", "harvest": "harvest",
    "tokenizer_eval": "tokeval", "data_prep": "prep", "pretrain": "dec", "eval": "bpb", "lm_eval": "lmeval", "analysis": "analysis",
}
# code -> (config key, meaning); the order is the order in a name, and codes must be prefix-free.
FACTOR_CODES: dict[str, tuple[str, str]] = {
    "tk": ("tokenizer_family", "tokenizer family (fanta|bpe|...)"), "lm": ("lambda_morph", "morphology loss weight"),
    "af": ("anchor_fraction", "parallel-anchor fraction of the batch"), "cur": ("curriculum", "anchor-fraction schedule, e.g. 0.5to0.1"),
    "lf": ("lambda_fair", "fairness (gini) loss weight"), "lr": ("lambda_rate", "rate-anchor loss weight"),
    "ta": ("target_rate_anchor", "target rate of the anchor language"), "vs": ("vocab_size", "vocabulary size, e.g. 128k"),
    "al": ("allocation", "vocabulary allocation rule: un (unconstrained) | eq (equal share) | fr (fair)"),
    "fv": ("fair_vocab", "fair vocabulary allocation on/off"),
    "oov": ("oov_mode", "OOV handling (hybrid|open|...)"), "hb": ("hash_buckets", "hash buckets for OOV spans"),
    "sz": ("model_size", "model size, e.g. 125m"), "st": ("steps", "training steps"), "plr": ("peak_lr", "peak learning rate"),
    "bs": ("batch_size", "global batch size"), "sq": ("seq_len", "sequence length"), "ab": ("ablation", "ablation id"),
    "ev": ("eval_name", "eval variant, e.g. inlang|zeroshot"), "on": ("evaluated", "short id of the evaluated model/run"),
    "sp": ("spec", "data spec name"), "sw": ("sweep", "sweep id"), "lg": ("language", "single language"),
}
ALLOCATION_CODES = {"unconstrained": "un", "equal_share": "eq", "fair": "fr"}
_CODES_BY_LEN = sorted(FACTOR_CODES, key=len, reverse=True)
_KEY_TO_CODE = {key: code for code, (key, _) in FACTOR_CODES.items()}
_TOKEN_VALUE = re.compile(r"^[a-z0-9._]+$")
_NAME_RE = re.compile(
    r"^(?P<exp>[a-z0-9_]+)\.(?P<stage>[a-z0-9_]+)\.(?P<kind>[a-z0-9_]+)(?:\.(?!s\d+(?:\.|$)|slurm\d+$)(?P<factors>[a-z0-9._-]+?))?(?:\.s(?P<seed>\d+))?"
    r"(?:\.slurm(?P<job>\d+))?$")
assert not any(a != b and b.startswith(a) for a in FACTOR_CODES for b in FACTOR_CODES), "factor codes must be prefix-free"


def allocation_code(allocation: str) -> str:
    """Return the `al` factor code of a vocabulary allocation rule name or code."""
    if allocation in ALLOCATION_CODES:
        return ALLOCATION_CODES[allocation]
    if allocation in ALLOCATION_CODES.values():
        return allocation
    raise ValueError(f"unknown allocation {allocation!r} (known: {sorted(ALLOCATION_CODES)})")


def fmt_value(value: Any) -> str:
    """Return the shortest filesystem-safe rendering of a factor value."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"negative factor value {value!r} is not encodable")
        text = f"{value:.10f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
        return text or "0"
    text = re.sub(r"[^a-z0-9._]+", "_", str(value).lower()).strip("_.")
    if not text:
        raise ValueError(f"factor value {value!r} has no encodable characters")
    return text


def _parse_value(text: str) -> Any:
    if re.fullmatch(r"\d+", text):
        return int(text)
    if re.fullmatch(r"\d+\.\d+", text):
        return float(text)
    return text


def _factor_tokens(factors: Mapping[str, Any]) -> list[str]:
    """Render factor tokens from codes or config keys, skipping None values."""
    resolved: dict[str, Any] = {}
    for key, value in factors.items():
        code = key if key in FACTOR_CODES else _KEY_TO_CODE.get(key)
        if code is None:
            raise KeyError(f"unknown factor {key!r}; register it in FACTOR_CODES (known: {sorted(FACTOR_CODES)})")
        if value is not None and value is not False:
            if code == "al":
                value = allocation_code(str(value))
            resolved[code] = f"{value // 1000}k" if code == "vs" and isinstance(value, int) and value % 1000 == 0 and value else value
    return [c + ("" if resolved[c] is True else fmt_value(resolved[c])) for c in FACTOR_CODES if c in resolved]


def make_run_name(exp: str, stage: str, kind: str, factors: Mapping[str, Any] | None = None, seed: int | None = None,
                  job_id: str | int | None = None) -> str:
    """Build `<exp>.<stage>.<kind>[.<factors>][.s<seed>][.slurm<job_id>]`, raising on invalid input."""
    if kind not in KINDS:
        raise KeyError(f"unknown run kind {kind!r} (known: {sorted(KINDS)})")
    head = [re.sub(r"[^a-z0-9_]+", "_", str(p).lower()).strip("_") for p in (exp, stage)]
    if not all(head):
        raise ValueError(f"empty experiment/stage in {exp!r}, {stage!r}")
    parts = [*head, kind]
    tokens = _factor_tokens(factors or {})
    if tokens:
        parts.append("-".join(tokens))
    if seed is not None:
        parts.append(f"s{int(seed)}")
    if job_id not in (None, ""):
        parts.append(f"slurm{int(job_id)}")
    name = ".".join(parts)
    if len(name) > MAX_NAME_LEN:
        raise ValueError(f"run name {name!r} is {len(name)} chars (> {MAX_NAME_LEN}); shorten the factors")
    return name


def parse_run_name(name: str) -> dict[str, Any] | None:
    """Invert `make_run_name`, returning None for legacy names."""
    m = _NAME_RE.match(name or "")
    if not m or m["kind"] not in KINDS:
        return None
    factors: dict[str, Any] = {}
    for token in (m["factors"] or "").split("-") if m["factors"] else []:
        code = next((c for c in _CODES_BY_LEN if token.startswith(c)), None)
        value = token[len(code):] if code else ""
        if code is None or code in factors or (value and not _TOKEN_VALUE.match(value)):
            return None
        factors[code] = _parse_value(value) if value else True
    return {"exp": m["exp"], "stage": m["stage"], "kind": m["kind"], "factors": factors,
            "seed": int(m["seed"]) if m["seed"] is not None else None, "job_id": m["job"]}


def describe_factors(factors: Mapping[str, Any]) -> str:
    """Describe factors as 'key=value' pairs in their fixed order."""
    by_code = {(k if k in FACTOR_CODES else _KEY_TO_CODE.get(k, k)): v for k, v in factors.items() if v is not None and v is not False}
    return ", ".join(f"{FACTOR_CODES[c][0]}={'yes' if by_code[c] is True else by_code[c]}" for c in FACTOR_CODES if c in by_code)


def make_tags(kind: str, stage: str | None = None, *, factors: Mapping[str, Any] | None = None, seed: int | None = None,
              spec_hash: str | None = None, git_commit: str | None = None, data_root: str | None = None, role: str | None = None,
              exp: str | None = None, family: str | None = None) -> list[str]:
    """Build the filterable W&B tags of a run."""
    by_code = {(k if k in FACTOR_CODES else _KEY_TO_CODE.get(k, k)): v for k, v in (factors or {}).items() if v is not None and v is not False}
    if isinstance(by_code.get("al"), str):
        by_code["al"] = allocation_code(by_code["al"])
    family = family or by_code.get("tk") or None
    tags = [f"kind:{kind}"] + ([f"stage:{stage}"] if stage else []) + ([f"exp:{exp}"] if exp else [])
    tags += [f"family:{fmt_value(family)}"] if family else []
    tags += [f"{c}{'' if by_code[c] is True else fmt_value(by_code[c])}" for c in ("lm", "af", "cur", "vs", "al", "oov", "sz") if c in by_code]
    tags += ([f"seed:{int(seed)}"] if seed is not None else []) + ([f"spec:{spec_hash[:12]}"] if spec_hash else [])
    tags += ([f"git:{git_commit[:8]}"] if git_commit else []) + ([f"data:{re.sub(r'[^A-Za-z0-9._-]+', '-', data_root)[-40:]}"] if data_root else [])
    tags += [f"role:{role}"] if role else []
    return [t[:64] for t in tags]


def make_notes(kind: str, *, factors: Mapping[str, Any] | None = None, seed: int | None = None, spec: str | None = None,
               control: str | None = None, role: str | None = None, extra: str | None = None) -> str:
    """Build a one-sentence human note for a run."""
    desc = KINDS.get(kind, kind)
    bits = [desc[0].upper() + desc[1:]]
    if factors and describe_factors(factors):
        bits.append(describe_factors(factors) + (f" (control: {control})" if control else ""))
    elif control:
        bits.append(f"(control: {control})")
    bits += ([f"role {role}"] if role else []) + ([f"seed {seed}"] if seed is not None else []) + ([f"spec {spec}"] if spec else [])
    return ", ".join(bits) + (f". {extra}" if extra else "")


def group_for(exp: str, sweep: str | None = None) -> str:
    """Return the W&B group: the experiment id, or `<exp>/sweep-<id>` for grid search trials."""
    return f"{exp}/sweep-{sweep}" if sweep else exp


def make_run_id(exp_id: str, job_name: str) -> str:
    """Return an 8-character run id that is stable across submits for the same experiment and job."""
    return hashlib.sha256(f"{exp_id}/{job_name}".encode()).hexdigest()[:8]


def env_safe(text: str) -> str:
    """Replace commas with semicolons because `sbatch --export` cannot carry a comma in a value."""
    return text.replace(",", ";")
