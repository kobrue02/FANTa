#!/bin/bash
# Evaluates every compared tokenizer, skipping those whose result is newer than the checkpoint: bash jobs/eval/latest_checkpoints.sh [--num-groups 50]

set -uo pipefail

PROJECT_ROOT=/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers
cd "$PROJECT_ROOT"

JOB_IDS=()

submit_if_stale() {
    local name="$1" output="$2" reference="$3"
    shift 3
    if [ -f "$output" ] && [ "$output" -nt "$reference" ]; then
        echo "  $name: $output is up to date (newer than $reference); skipping"
        return
    fi
    local jobid
    jobid=$(sbatch --parsable "$@")
    echo "  $name: submitted job $jobid (output=$output will be older than $reference until it finishes)"
    JOB_IDS+=("$jobid")
}

echo "=== This project's own trained tokenizers ==="
# tokenizer -> checkpoint glob (bpe is .json, everything else is .pt)
declare -A PATTERNS=(
    [manta]="manta_*.pt"
    [fanta]="fanta_*.pt"
    [superbpe]="superbpe_*.pt"
    [bpe]="bpe_*.json"
    [parity_bpe]="parity_bpe_*.json"
)
for tok in "${!PATTERNS[@]}"; do
    pattern="${PATTERNS[$tok]}"
    latest=$(ls -t checkpoints/$pattern 2>/dev/null | head -1)
    if [ -z "$latest" ]; then
        echo "  $tok: no checkpoint found matching checkpoints/$pattern; skipping"
        continue
    fi
    submit_if_stale "$tok" "output/results/${tok}_comparison.json" "$latest" \
        jobs/eval/evaluate.sh "$tok" --checkpoint "$latest" \
        --eval-data-source bouquet_test --output "output/results/${tok}_comparison.json" "$@"
done

echo "=== External hf_frontier panel ==="
submit_if_stale "hf_frontier" "output/results/hf_frontier_comparison.json" "configs/eval/hf_frontier.yml" \
    jobs/eval/hf_frontier.sh -c configs/eval/hf_frontier.yml

echo "=== BLT (entropy-based dynamic patching) ==="
# BLT is a ~16-20 h job, hence the skip-if-up-to-date logic.
submit_if_stale "blt" "output/results/blt_comparison.json" "configs/eval/blt.yml" \
    jobs/eval/blt.sh -c configs/eval/blt.yml

if [ "${#JOB_IDS[@]}" -eq 0 ]; then
    echo "Nothing to submit; every system's results are already up to date."
    echo "(Run 'sbatch jobs/combine/combine_and_generate_figures.sh' directly if you want to force-regenerate figures anyway.)"
    exit 0
fi

DEP=$(IFS=:; echo "${JOB_IDS[*]}")
FIGJOB=$(sbatch --parsable --dependency="afterany:$DEP" jobs/combine/combine_and_generate_figures.sh)
echo "Submitted ${#JOB_IDS[@]} evaluation job(s): ${JOB_IDS[*]}"
echo "Figures will regenerate automatically once they finish; job $FIGJOB (dependency=afterany:$DEP)"
