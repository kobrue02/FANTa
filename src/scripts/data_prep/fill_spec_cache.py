"""Fill the per-spec role cache so FANTA trainings read the data spec locally instead of re-streaming it."""

import argparse
import json
import os
import sys
import time

from common.data.spec import cache
from common.data.spec.checks import validate
from common.data.spec.schema import load_spec, spec_hash

DEFAULT_ROLES = "tokenizer_train_anchor,tokenizer_train_text,tuning_dev"  # fanta.spec_data ANCHOR_ROLE, TEXT_ROLE, DEV_ROLE
EVAL_ROLE = "tokenizer_eval"  # cached per part (parts/<key>/), so any subset of eval parts is served from the same entries



def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fill the role cache of a data spec.")
    p.add_argument("--spec", required=True)
    p.add_argument("--cache-dir", required=True, help="Cache root.")
    p.add_argument("--roles", default=DEFAULT_ROLES, help="Comma-separated roles.")
    p.add_argument("--workers", type=int, default=8, help="Parallel fetch threads.")
    p.add_argument("--force", action="store_true", help="Rebuild finished caches.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    spec = load_spec(args.spec)
    validate(spec).raise_if_errors()
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    missing = [r for r in roles if r not in spec.roles]
    if missing:
        raise SystemExit(f"spec {spec.name!r} has no role(s) {missing} (has {sorted(spec.roles)})")
    cache_dir = os.path.expandvars(args.cache_dir)
    failed = []
    jobs = [(role, None) for role in roles if role != EVAL_ROLE]
    if EVAL_ROLE in roles:
        jobs += [(EVAL_ROLE, p.name) for p in spec.role(EVAL_ROLE).parts]
    for role, unit in jobs:
        t0 = time.time()
        label = role if unit is None else f"{role}.{unit}"
        already = not args.force and cache.cache_status(spec, role, cache_dir, unit=unit) is not None
        try:
            done = cache.fill_role_cache(spec, role, cache_dir, workers=args.workers, force=args.force, unit=unit,
                                         validate_spec=False, log=lambda m: print(f"[fill_spec_cache] {m}", flush=True))
        except Exception as e:  # noqa: BLE001  one failed role must not hide the others; the exit code reports it
            print(f"[fill_spec_cache] {label}: FAILED {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            failed.append(label)
            continue
        print(f"[fill_spec_cache] {label}: {done['items']:,} items, {done['texts']:,} texts, {done['bytes'] / 1e6:,.1f} MB, "
              f"{time.time() - t0:.1f} s{' (already complete, no-op)' if already else ''}, peak RSS {cache.peak_rss_mb():.0f} MB", flush=True)
    if failed:
        print(f"[fill_spec_cache] incomplete roles: {failed}", file=sys.stderr)
        return 1
    root = os.path.join(cache_dir, spec_hash(spec))
    os.makedirs(root, exist_ok=True)  # eval-only runs store parts under <cache>/parts/
    sentinel = os.path.join(root, "DONE")
    previous = {}
    if os.path.exists(sentinel):
        with open(sentinel) as f:
            previous = json.load(f)
    merged = sorted(set(previous.get("roles", [])) | set(roles))
    cache._atomic_write_json(sentinel, {"spec_hash": spec_hash(spec), "spec_name": spec.name, "roles": merged,
                                        "format": cache.FORMAT_VERSION, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"[fill_spec_cache] cache complete for roles {roles}: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
