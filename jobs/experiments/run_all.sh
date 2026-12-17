#!/bin/bash
# Experiment driver entry point; run on the cluster login node from the repo root.
# Usage: bash jobs/experiments/run_all.sh [--smoke] [--dry-run] [--manifest F] [--stage S] [--from S] [--auto-gates] [--retry-failed]
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT" || exit 1
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PROJECT_ROOT="$ROOT"
if [ -f .venv/bin/activate ] && command -v uv >/dev/null 2>&1; then uv sync --frozen --quiet || echo "WARNING: uv sync failed" >&2; fi

MANIFEST=configs/experiments/aligned_v1.yml
STAGES=(0a_sweep G0a_i 0a_grid G0a 0b G0b 1 G1 2)
SELECT=""; FROM=""; DRY=0; PASS=(--accept-manifest-change)
while [ $# -gt 0 ]; do
    case "$1" in
        --manifest) MANIFEST=$2; shift 2 ;;
        --smoke) MANIFEST=configs/experiments/aligned_v1_smoke.yml; shift ;;
        --dry-run) DRY=1; shift ;;
        --stage|--only) SELECT=$2; shift 2 ;;
        --from) FROM=$2; shift 2 ;;
        --auto-gates|--retry-failed|--accept-manifest-change|--allow-other-checkout) PASS+=("$1"); shift ;;
        --poll-seconds|--timeout-hours) PASS+=("$1" "$2"); shift 2 ;;
        -h|--help) sed -n 2,3p "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done

if [ "$DRY" = 1 ]; then
    ARGS=(--manifest "$MANIFEST" --dry-run "${PASS[@]}")
    [ -n "$SELECT" ] && ARGS+=(--stage "$SELECT")
    [ -n "$FROM" ] && ARGS+=(--from "$FROM")
    exec python -m experiments run "${ARGS[@]}"
fi

RUN=()
if [ -n "$SELECT" ]; then
    RUN=("$SELECT")
else
    START=0
    if [ -n "$FROM" ]; then
        START=-1
        for i in "${!STAGES[@]}"; do [ "${STAGES[$i]}" = "$FROM" ] && START=$i; done
        [ "$START" -lt 0 ] && { echo "unknown stage $FROM (stages: ${STAGES[*]})" >&2; exit 2; }
    fi
    RUN=("${STAGES[@]:$START}")
fi
for st in "${RUN[@]}"; do
    echo "=== $st"
    python -m experiments run --manifest "$MANIFEST" --stage "$st" ${PASS[@]+"${PASS[@]}"}
    rc=$?
    if [ "$rc" -eq 3 ]; then exit 3; fi
    if [ "$rc" -ne 0 ]; then echo "stage $st failed (exit $rc)" >&2; exit "$rc"; fi
done
