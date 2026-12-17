#!/bin/bash
# Compact cluster status: queue, sacct and log tails for recent or given jobs.
B="${B:-/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers}"
LINES=6
if [ "$1" = "-n" ]; then LINES="$2"; shift 2; fi
IDS=("$@")
cd "$(dirname "$0")/.." || exit 1

echo "== queue ($(date '+%a %d %b %H:%M'))"
squeue -u "$USER" -o "%.9i %.14j %.12P %.8T %.9M %.20S %.12R" | cut -c1-110

echo "== sacct"
if [ ${#IDS[@]} -gt 0 ]; then
    sacct -X -n -j "$(IFS=,; echo "${IDS[*]}")" --format=JobID,JobName%22,Partition%13,State%11,ExitCode,Elapsed,End
else
    sacct -X -n --starttime=now-8hours --format=JobID,JobName%22,Partition%13,State%11,ExitCode,Elapsed,End | grep -v "^ *[0-9]* *bash"
fi

if [ ${#IDS[@]} -eq 0 ]; then
    mapfile -t IDS < <(squeue -u "$USER" -h -t RUNNING -o "%i")
fi
for id in "${IDS[@]}"; do
    log=$(ls -t "$B"/logs/*_"$id".out logs/*_"$id".out logs/*"$id"*.out 2>/dev/null | head -1)
    [ -z "$log" ] && continue
    echo "== log $id ($log)"
    grep -v "^wandb\|Warning\|warn" "$log" | tail -n "$LINES" | cut -c1-200
done
