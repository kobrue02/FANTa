"""Schema, validation and accessors of the opt-in `vs_sweep` manifest block."""

from typing import Any

from experiments.config.manifest import RESOURCE_KEYS

VS_KEYS = {"enabled", "sizes", "allocations", "fair_target", "fanta_rank", "embedding_dim", "resources"}
VS_RESOURCE_TYPES = ("vs_fanta_select", "vs_fanta_spans", "vs_fanta_oov")
ALLOWED = {"fanta": ("unconstrained", "equal_share", "fair")}


def vs_of(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Returns the vs_sweep block if enabled, else None."""
    vs = raw.get("vs_sweep")
    return vs if isinstance(vs, dict) and vs.get("enabled") is True else None


def validate_block(raw: dict[str, Any], errors: list[str]) -> None:
    """Appends every problem of the vs_sweep block to `errors`."""
    vs = raw.get("vs_sweep")
    if vs is None:
        return
    if not isinstance(vs, dict):
        errors.append("vs_sweep: expected a mapping")
        return
    for k in sorted(set(vs) - VS_KEYS):
        errors.append(f"vs_sweep: unknown key {k!r} (allowed: {sorted(VS_KEYS)})")
    if not isinstance(vs.get("enabled"), bool):
        errors.append("vs_sweep.enabled must be true or false")
        return
    if not vs["enabled"]:
        return
    sizes = vs.get("sizes")
    if not (isinstance(sizes, list) and sizes and all(isinstance(s, int) and not isinstance(s, bool) and s >= 1000 for s in sizes) and sizes == sorted(set(sizes))):
        errors.append("vs_sweep.sizes: a strictly increasing list of integers >= 1000")
    allocs = vs.get("allocations")
    if not isinstance(allocs, dict) or set(allocs) != set(ALLOWED):
        errors.append("vs_sweep.allocations must map fanta to a list of allocation rules")
    else:
        for system, rules in allocs.items():
            if not (isinstance(rules, list) and rules and len(set(rules)) == len(rules) and set(rules) <= set(ALLOWED[system])):
                errors.append(f"vs_sweep.allocations.{system}: a non-empty list of distinct rules from {ALLOWED[system]}")
    if vs.get("fair_target", "tokens") not in ("tokens", "bytes"):
        errors.append("vs_sweep.fair_target must be tokens or bytes")
    if not (isinstance(vs.get("fanta_rank"), int) and vs["fanta_rank"] >= 1):
        errors.append("vs_sweep.fanta_rank: integer >= 1 (which G0b-promoted FANTA, 1 = best)")
    elif vs["fanta_rank"] > int(raw.get("gates", {}).get("G0b", {}).get("promote", 1)):
        errors.append("vs_sweep.fanta_rank exceeds gates.G0b.promote")
    if not (isinstance(vs.get("embedding_dim"), int) and vs["embedding_dim"] > 0):
        errors.append("vs_sweep.embedding_dim: the model width d of the embedding-parameter column 2*|V|*d (positive integer)")
    res = vs.get("resources")
    if not isinstance(res, dict) or set(res) != set(VS_RESOURCE_TYPES):
        errors.append(f"vs_sweep.resources must define exactly {list(VS_RESOURCE_TYPES)}")
    else:
        for jt, r in res.items():
            if not isinstance(r, dict) or set(r) != RESOURCE_KEYS:
                errors.append(f"vs_sweep.resources.{jt}: keys must be exactly {sorted(RESOURCE_KEYS)}")
