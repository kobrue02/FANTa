#!/bin/bash
#SBATCH --job-name=exp_wait
#SBATCH --partition=cpu_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=72:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Waits on one CPU core for files, then runs a script (chains a step without --dependency=afterok).
# Usage: sbatch jobs/experiments/wait_for_files.sh [opts] -- <script.sh>   (--files a,b | --dirs-json J --dirs-file F)
ORIG_ARGS=("$@")
FILES=""; DIRS_JSON=""; DIRS_FILE=""; IDLE_DIR=""; MAX_IDLE_H=12; POLL=300; ALIVE=""; MARGIN=900
while [ $# -gt 0 ]; do
    case "$1" in
        --files) FILES=$2; shift 2 ;;
        --dirs-json) DIRS_JSON=$2; shift 2 ;;
        --dirs-file) DIRS_FILE=$2; shift 2 ;;
        --idle-dir) IDLE_DIR=$2; shift 2 ;;
        --max-idle-h) MAX_IDLE_H=$2; shift 2 ;;
        --alive-names) ALIVE=$2; shift 2 ;;
        --poll) POLL=$2; shift 2 ;;
        --resubmit-margin) MARGIN=$2; shift 2 ;;
        --) shift; break ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
SCRIPT=$1
if [ -z "$SCRIPT" ] || [ ! -f "$SCRIPT" ]; then
    echo "usage: sbatch jobs/experiments/wait_for_files.sh [opts] -- <script.sh>" >&2
    exit 2
fi
if [ -z "$EXPERIMENT_NO_ENV" ]; then  # EXPERIMENT_NO_ENV=1: tests run this script off-cluster
    source "${PROJECT_ROOT:-/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers}/jobs/experiments/_env.sh" || exit 1
    mkdir -p logs
fi
IFS=',' read -r -a FILE_ARR <<< "$FILES"
IFS=',' read -r -a ALIVE_ARR <<< "$ALIVE"

limit_seconds() {  # this job's --time in seconds (WAIT_LIMIT_S overrides, for tests); empty when unknown
    if [ -n "$WAIT_LIMIT_S" ]; then echo "$WAIT_LIMIT_S"; return; fi
    [ -n "$SLURM_JOB_ID" ] || return
    scontrol show job "$SLURM_JOB_ID" 2>/dev/null | python3 -c "
import re, sys
m = re.search(r'TimeLimit=(?:(\d+)-)?(\d+):(\d+):(\d+)', sys.stdin.read())
if m:
    d, h, mi, s = (int(x or 0) for x in m.groups())
    print(((d * 24 + h) * 60 + mi) * 60 + s)
"
}

resubmit_self() {  # same arguments, name, partition, time limit; the new job continues the wait
    local info
    info=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | python3 -c "
import os, re, sys
t = sys.stdin.read()
g = lambda k: (re.search(k + r'=(\S+)', t) or [None, ''])[1]
out = g('StdOut')
logdir = os.path.dirname(out) if out else 'logs'
print(' '.join(['--job-name=' + g('JobName'), '--partition=' + g('Partition'), '--time=' + g('TimeLimit'), '--cpus-per-task=1',
                 '--output=' + logdir + '/%x_%j.out', '--error=' + logdir + '/%x_%j.err', '--signal=B:TERM@300', '--mem=2G']))
")
    echo "resubmitting this waiter: sbatch $info $0 ${ORIG_ARGS[*]}"
    # shellcheck disable=SC2086
    sbatch --parsable $info --export=ALL "$0" "${ORIG_ARGS[@]}"
}

on_term() {
    echo "SIGTERM: resubmitting before the limit"
    resubmit_self && exit 0
    exit 1
}
trap on_term TERM

nap() { sleep "$1" & wait $!; }  # interruptible, so the TERM trap runs promptly

missing() {  # prints the first missing path (empty when everything exists)
    local f
    for f in "${FILE_ARR[@]}"; do
        [ -z "$f" ] && continue
        [ -e "$f" ] || { echo "$f"; return; }
    done
    if [ -n "$DIRS_JSON" ]; then
        [ -f "$DIRS_JSON" ] || { echo "$DIRS_JSON"; return; }
        python3 - "$DIRS_JSON" "$DIRS_FILE" <<'PY'
import json, os, sys
for job in json.load(open(sys.argv[1])):
    p = os.path.join(job["dir"], sys.argv[2])
    if not os.path.exists(p):
        print(p)
        break
PY
    fi
}

sizes() {  # a fingerprint of the sizes of every awaited file
    local f
    for f in "${FILE_ARR[@]}"; do [ -n "$f" ] && wc -c < "$f" 2>/dev/null; done
}

alive() {  # 0 when a job with one of the --alive-names is queued or running
    [ "${#ALIVE_ARR[@]}" -gt 0 ] && [ -n "${ALIVE_ARR[0]}" ] || return 1
    command -v squeue >/dev/null 2>&1 || return 1
    local names n
    names=$(squeue -u "${USER:-$(id -un)}" -h -o %j 2>/dev/null)
    for n in "${ALIVE_ARR[@]}"; do
        printf '%s\n' "$names" | grep -Fxq -- "$n" && return 0
    done
    return 1
}

dead_idle() {  # prints "dead" when the newest file under IDLE_DIR is older than MAX_IDLE_H hours
    python3 - "$IDLE_DIR" "$MAX_IDLE_H" <<'PY'
import os, sys, time
newest = max((os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(sys.argv[1]) for f in fs), default=None)
if newest is not None and (time.time() - newest) / 3600.0 >= float(sys.argv[2]):
    print("dead")
PY
}

LIMIT=$(limit_seconds)
echo "waiting for: files=[$FILES] dirs-json=[$DIRS_JSON/$DIRS_FILE] (poll ${POLL}s, idle-dir=[$IDLE_DIR], alive-names=[$ALIVE], limit=${LIMIT:-unknown}s)"
while true; do
    if [ -n "$LIMIT" ] && [ "$SECONDS" -ge $((LIMIT - MARGIN)) ]; then
        resubmit_self && exit 0
        echo "could not resubmit this waiter" >&2
        exit 1
    fi
    M=$(missing)
    if [ -z "$M" ]; then
        S1=$(sizes); nap "$POLL"; S2=$(sizes)
        [ "$S1" = "$S2" ] && [ -z "$(missing)" ] && break
        continue
    fi
    if [ -n "$IDLE_DIR" ] && [ -d "$IDLE_DIR" ] && ! alive; then
        if [ "$(dead_idle)" = "dead" ]; then
            echo "Nothing is queued/running for this chain, the newest file under $IDLE_DIR is older than ${MAX_IDLE_H}h and $M is still missing: the run looks dead, NOT continuing." >&2
            exit 1
        fi
    fi
    nap "$POLL"
done
echo "all awaited files exist; running $SCRIPT"
bash "$SCRIPT"
