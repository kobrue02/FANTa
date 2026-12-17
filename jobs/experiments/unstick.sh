#!/bin/bash
# Unsticks queued experiment jobs from the login node; calls only squeue and scontrol.
#   bash jobs/experiments/unstick.sh [--apply] [<experiment id>]   # without --apply: dry run
set -uo pipefail
APPLY=0
EXPS=()
BAD_NODE=${BAD_NODE:-uc3n071}
PARTS=${PARTS:-gpu_a100_il,gpu_h100,gpu_h100_il}
while [ $# -gt 0 ]; do
    case "$1" in
        --apply) APPLY=1; shift ;;
        --bad-node) BAD_NODE=$2; shift 2 ;;
        --partitions) PARTS=$2; shift 2 ;;
        -h|--help) sed -n 2,19p "$0"; exit 0 ;;
        -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
        *) EXPS+=("$1"); shift ;;
    esac
done
[ ${#EXPS[@]} -eq 0 ] && EXPS=(aligned_v2 aligned_v3)

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ME=${USER:-$(id -un)}
run() {
    if [ "$APPLY" = 1 ]; then
        "$@"
    else
        echo "    (dry run) $*"
    fi
}

QUEUE=$(squeue -u "$ME" -h -o "%i|%j|%T|%r|%P") || { echo "squeue failed; is the scheduler reachable?" >&2; exit 1; }
[ "$APPLY" = 1 ] || echo "DRY RUN: nothing is changed (add --apply)."

for exp in "${EXPS[@]}"; do
    echo "== $exp"
    lines=$(printf '%s\n' "$QUEUE" | awk -F'|' -v p="$exp." 'index($2, p) == 1')
    if [ -z "$lines" ]; then
        echo "  no jobs in the queue"
    else
        echo "  jobs by state:"
        printf '%s\n' "$lines" | awk -F'|' '{c[$3]++} END {for (k in c) printf "    %-10s %d\n", k, c[k]}' | sort
        held=$(printf '%s\n' "$lines" | awk -F'|' '$3 == "PENDING" && $4 ~ /[Hh]eld/ {print $1}')
        for id in $held; do
            echo "  held job $id: exclude $BAD_NODE and release"
            run scontrol update JobId="$id" ExcNodeList="$BAD_NODE"
            run scontrol release "$id"
        done
        widen=$(printf '%s\n' "$lines" | awk -F'|' '$3 == "PENDING" && $4 !~ /Dependency|[Hh]eld/ && $2 ~ /\.train$/ && $5 ~ /gpu_a100_il/ && $5 !~ /gpu_h100/ {print $1}')
        for id in $widen; do
            echo "  pending training $id: widen partitions to $PARTS"
            run scontrol update JobId="$id" Partition="$PARTS"
        done
        [ -z "$held$widen" ] && echo "  nothing to unstick"
    fi
    manifest="$ROOT/configs/experiments/$exp.yml"
    if [ "${UNSTICK_NO_STATUS:-0}" != 1 ] && [ -f "$manifest" ]; then
        echo "  driver status:"
        PY=$ROOT/.venv/bin/python
        [ -x "$PY" ] || PY=python3
        (cd "$ROOT" && PYTHONPATH=src "$PY" -m experiments status --manifest "configs/experiments/$exp.yml" 2>&1 \
            | awk '/^stage/ {s = $2} /^  [a-z]+ +[0-9]/ {c[s " " $1]++} END {for (k in c) print "    " k, c[k]}' | sort)
    fi
done
