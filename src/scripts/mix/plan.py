"""Plan how many UTF-8 bytes of each source to take per language for a given total size of the pretraining mix."""

import argparse
import json
import math
import os
from dataclasses import dataclass

SUPPLY_PATH = os.path.join(os.path.dirname(__file__), "supply.json")
SOURCES = ("fineweb_edu_en", "wikipedia", "opus100", "fineweb2")


@dataclass(frozen=True)
class Shares:
    web: float = 0.84
    wikipedia: float = 0.05
    parallel: float = 0.06
    english: float = 0.05

    def __post_init__(self) -> None:
        if not math.isclose(self.web + self.wikipedia + self.parallel + self.english, 1.0, abs_tol=1e-9):
            raise ValueError("shares must sum to 1")


def waterfill(supply: dict[str, float], total: float) -> dict[str, float]:
    """Split `total` equally over languages, redistributing what exceeds a language's supply."""
    alloc = {lang: 0.0 for lang in supply}
    remaining, pending = total, sorted(supply, key=lambda l: supply[l])
    while pending:
        share = remaining / len(pending)
        lang = pending[0]
        if supply[lang] <= share:
            alloc[lang] = float(supply[lang])
            remaining -= supply[lang]
            pending.pop(0)
        else:
            for l in pending:
                alloc[l] = share
            break
    return alloc


def plan_mix(total_bytes: float, supply: dict[str, dict[str, float]], shares: Shares = Shares()) -> dict[str, dict[str, int]]:
    """Return {source: {lang: bytes}} summing to total_bytes, or less if the supply is smaller."""
    plan: dict[str, dict[str, float]] = {}
    plan["fineweb_edu_en"] = {"en": shares.english * total_bytes}
    plan["wikipedia"] = waterfill(supply["wikipedia"], shares.wikipedia * total_bytes)
    plan["opus100"] = waterfill(supply["opus100"], shares.parallel * total_bytes)
    web_total = total_bytes - sum(sum(d.values()) for d in plan.values())  # includes every unmet share
    plan["fineweb2"] = waterfill(supply["fineweb2"], web_total)
    return {src: {lang: int(b) for lang, b in d.items() if b >= 1} for src, d in plan.items()}


def per_language(plan: dict[str, dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in plan.values():
        for lang, b in d.items():
            out[lang] = out.get(lang, 0) + b
    return out


def expected_tokens(plan: dict[str, dict[str, int]], bytes_per_token: dict[str, float], default: float | None = None) -> float:
    """Tokens a tokenizer produces on the plan, from its measured bytes/token per language."""
    total = 0.0
    for lang, b in per_language(plan).items():
        bpt = bytes_per_token.get(lang, default)
        if bpt is None:
            raise KeyError(f"no bytes/token for {lang!r}")
        total += b / bpt
    return total


def total_for_tokens(target_tokens: float, supply: dict[str, dict[str, float]], bytes_per_token: dict[str, float],
                     shares: Shares = Shares(), default: float | None = None) -> float:
    """Total byte budget at which the plan yields `target_tokens` tokens (bisection)."""
    lo, hi = 1.0, 1e15
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if expected_tokens(plan_mix(mid, supply, shares), bytes_per_token, default) < target_tokens:
            lo = mid
        else:
            hi = mid
    return hi


def is_nested(small: dict[str, dict[str, int]], large: dict[str, dict[str, int]]) -> bool:
    return all(b <= large.get(src, {}).get(lang, 0) for src, d in small.items() for lang, b in d.items())


def summary(plan: dict[str, dict[str, int]], supply: dict[str, dict[str, float]]) -> str:
    total = sum(sum(d.values()) for d in plan.values())
    lines = [f"total {total / 1e9:,.1f} GB over {len(per_language(plan))} languages"]
    for src in SOURCES:
        d = plan.get(src, {})
        limited = [l for l, b in d.items() if b >= supply.get(src, {}).get(l, math.inf) - 1]
        lines.append(f"  {src:15s} {sum(d.values()) / 1e9:8.1f} GB  {len(d):3d} languages, {len(limited):3d} taking all they have")
    return "\n".join(lines)


def load_supply(path: str = SUPPLY_PATH) -> dict[str, dict[str, float]]:
    with open(path) as f:
        return json.load(f)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plan how many bytes of each source and language the pretraining mix takes.")
    p.add_argument("--supply", default=SUPPLY_PATH)
    p.add_argument("--total-gb", type=float, default=None, help="Total text in GB.")
    p.add_argument("--target-tokens", type=float, default=None, help="Alternative to --total-gb.")
    p.add_argument("--bytes-per-token-json", default=None, help="calibrate.py output, needed with --target-tokens.")
    p.add_argument("--default-bytes-per-token", type=float, default=None)
    p.add_argument("--web", type=float, default=Shares.web)
    p.add_argument("--wikipedia", type=float, default=Shares.wikipedia)
    p.add_argument("--parallel", type=float, default=Shares.parallel)
    p.add_argument("--english", type=float, default=Shares.english)
    p.add_argument("--nested-in", default=None, help="Assert this plan is a per-language prefix of that plan JSON.")
    p.add_argument("--out", default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    supply = load_supply(args.supply)
    shares = Shares(args.web, args.wikipedia, args.parallel, args.english)
    if args.total_gb is not None:
        total = args.total_gb * 1e9
    elif args.target_tokens and args.bytes_per_token_json:
        with open(args.bytes_per_token_json) as f:
            bpt = json.load(f)
        total = total_for_tokens(args.target_tokens, supply, bpt, shares, args.default_bytes_per_token)
        print(f"{args.target_tokens:,.0f} tokens need {total / 1e9:,.1f} GB of text for this tokenizer")
    else:
        raise SystemExit("give --total-gb, or --target-tokens with --bytes-per-token-json")
    plan = plan_mix(total, supply, shares)
    print(summary(plan, supply))
    if args.nested_in:
        with open(args.nested_in) as f:
            larger = json.load(f)["sources"]
        if not is_nested(plan, larger):
            raise SystemExit(f"NOT nested in {args.nested_in}: some source/language gets more bytes here than in the larger plan")
        print(f"nested in {args.nested_in}: every per-language budget here is a prefix of the larger plan's")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"total_bytes": int(total), "shares": vars(args) | {}, "sources": plan}, f, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
