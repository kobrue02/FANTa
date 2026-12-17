#!/bin/bash
#SBATCH --job-name=pretrain_data_prep
#SBATCH --partition=cpu_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=konrad-rudolf.brueggemann@student.uni-tuebingen.de

# Offline tokenization of a corpus into token shards: sbatch jobs/prep/pretraining_data.sh -c <config.yml> (needs HF_TOKEN)

PROJECT_ROOT=/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers

ORIG_ARGS=("$@")

WORK_ROOT=/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers

if command -v lfs >/dev/null 2>&1; then
    QUOTA_MOUNT=$(df --output=target "$PROJECT_ROOT" 2>/dev/null | tail -1)
    QUOTA_LINE=$(lfs quota -u "$(whoami)" "$QUOTA_MOUNT" 2>/dev/null | awk 'NR==3')
    QUOTA_KBYTES=$(awk '{print $2}' <<< "$QUOTA_LINE" | tr -d '*')
    QUOTA_BLIMIT=$(awk '{print $4}' <<< "$QUOTA_LINE")
    if [[ "$QUOTA_KBYTES" =~ ^[0-9]+$ && "$QUOTA_BLIMIT" =~ ^[0-9]+$ && "$QUOTA_BLIMIT" -gt 0 ]]; then
        QUOTA_PCT=$((QUOTA_KBYTES * 100 / QUOTA_BLIMIT))
        echo "Preflight: Lustre quota on $QUOTA_MOUNT at ${QUOTA_PCT}% (${QUOTA_KBYTES}K / ${QUOTA_BLIMIT}K hard limit)."
        if [ "$QUOTA_PCT" -ge 95 ]; then
            echo "Quota on $QUOTA_MOUNT is at ${QUOTA_PCT}%; too close to the hard limit to safely start this run. Free space or move heavy dirs to a larger workspace before resubmitting." >&2
            exit 1
        fi
    fi
fi

module load devel/python/3.13.3-llvm-19.1

if [ -z "$HF_TOKEN" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi
export HF_HOME=$WORK_ROOT/.cache/huggingface
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME"

source $PROJECT_ROOT/.venv/bin/activate
cd $PROJECT_ROOT
uv sync
mkdir -p logs pretrain_data

# Resolve output_dir from the received args via systems.pretraining.data_prep's own parsing.
OUTPUT_DIR=$(python3 -c "
import sys
from systems.pretraining.data_prep import build_arg_parser
from common.utils.config_file import parse_args_with_config
args = parse_args_with_config(build_arg_parser(), sys.argv[1:])
print(args.output_dir)
" "$@")
CKPT_PATH="$OUTPUT_DIR/prep_checkpoint.json"

checkpoint_tokens() {
    python3 -c "
import json
try:
    with open('$1') as f:
        print(json.load(f).get('total_tokens', 0))
except FileNotFoundError:
    print(0)
"
}
BEFORE_TOKENS=$(checkpoint_tokens "$CKPT_PATH")

check_and_resubmit() {
    if [ -f "$OUTPUT_DIR/shards_meta.json" ]; then
        echo "Data prep complete."
        exit 0
    fi

    echo "shards_meta.json not found in $OUTPUT_DIR; checking for progress to resume from."
    AFTER_TOKENS=$(checkpoint_tokens "$CKPT_PATH")
    if [ "$AFTER_TOKENS" -le "$BEFORE_TOKENS" ]; then
        echo "No progress made this run (before=$BEFORE_TOKENS after=$AFTER_TOKENS tokens); NOT resubmitting. Check logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err." >&2
        exit 1
    fi

    TIME_LIMIT=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'TimeLimit=\K\S+')

    echo "Progress made this run: $BEFORE_TOKENS -> $AFTER_TOKENS tokens. Resubmitting..."
    sbatch --time="$TIME_LIMIT" jobs/prep/pretraining_data.sh "${ORIG_ARGS[@]}"
    SBATCH_EXIT=$?
    if [ "$SBATCH_EXIT" -ne 0 ]; then
        echo "Resubmission via sbatch failed (exit $SBATCH_EXIT); resume manually with:" >&2
        echo "  sbatch --time=$TIME_LIMIT jobs/prep/pretraining_data.sh ${ORIG_ARGS[*]}" >&2
        exit 1
    fi
    echo "Resubmitted successfully."
    exit 0
}

on_term() {
    echo "Received SIGTERM ($((120))s from --signal=B:TERM@120); stopping the tokenizer and resubmitting early."
    kill -TERM "$CHILD_PID" 2>/dev/null
    wait "$CHILD_PID" 2>/dev/null
    check_and_resubmit
}
trap on_term TERM

echo "Starting pretraining data prep with args: $@"
python3 -m systems.pretraining.data_prep "$@" &
CHILD_PID=$!
wait "$CHILD_PID"
check_and_resubmit
