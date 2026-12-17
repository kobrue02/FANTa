#!/bin/bash
#SBATCH --job-name=pretrain_oov
#SBATCH --partition=gpu_a100_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=konrad-rudolf.brueggemann@student.uni-tuebingen.de

# OOV-bytes variant of jobs/pretrain/pretraining.sh (launches systems.pretraining.oov.cli); keep in sync with it.


PROJECT_ROOT=/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers
WORK_ROOT=/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers  # larger-quota scratch; see jobs/prep/pretraining_data.sh

ORIG_ARGS=("$@")

module load devel/cuda/12.8
module load devel/python/3.13.3-llvm-19.1
echo "CUDA: $CUDA_HOME"
unset LD_LIBRARY_PATH  # avoids the cuda module's older cuDNN shadowing PyTorch's bundled one

export TORCH_EXTENSIONS_DIR=$PROJECT_ROOT/.cache/torch_extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p "$TORCH_EXTENSIONS_DIR"

if [ -z "$HF_TOKEN" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi
export HF_HOME=$WORK_ROOT/.cache/huggingface
mkdir -p "$HF_HOME"

source $PROJECT_ROOT/.venv/bin/activate
cd $PROJECT_ROOT
uv sync
mkdir -p logs checkpoints/pretrain

CFG_INFO=$(python3 -c "
import sys
from systems.pretraining.oov import train
from systems.pretraining.oov.cli import build_arg_parser
from common.utils.config_file import config_from_args, parse_args_with_config
args = parse_args_with_config(build_arg_parser(), sys.argv[1:])
cfg = config_from_args(args, train.TrainOovConfig)
print(cfg.output_dir)
print(cfg.total_steps)
print(cfg.shard_dir)
" "$@")
OUTPUT_DIR=$(echo "$CFG_INFO" | sed -n '1p')
TOTAL_STEPS=$(echo "$CFG_INFO" | sed -n '2p')
SHARD_DIR=$(echo "$CFG_INFO" | sed -n '3p')
echo "Resolved output_dir=$OUTPUT_DIR total_steps=$TOTAL_STEPS shard_dir=$SHARD_DIR"

if [ -n "$TMPDIR" ]; then
    LOCAL_SHARD_DIR="$TMPDIR/shard_data"
    echo "Staging shard_dir to local SSD: $SHARD_DIR -> $LOCAL_SHARD_DIR"
    time cp -a "$SHARD_DIR" "$LOCAL_SHARD_DIR"
    TRAIN_SHARD_DIR="$LOCAL_SHARD_DIR"
else
    echo "\$TMPDIR not set; skipping local-SSD staging, reading shard_dir directly from $SHARD_DIR"
    TRAIN_SHARD_DIR="$SHARD_DIR"
fi

latest_checkpoint() {
    ls "$1"/step_*.pt 2>/dev/null | sed -E 's#.*/step_([0-9]+)\.pt#\1 &#' | sort -n | tail -1 | cut -d' ' -f2-
}

BEFORE_CKPT=$(latest_checkpoint "$OUTPUT_DIR")
if [ -n "$BEFORE_CKPT" ]; then
    BEFORE_STEP=$(basename "$BEFORE_CKPT" | sed -E 's/step_([0-9]+)\.pt/\1/')
else
    BEFORE_STEP=0
fi

NUM_GPUS="${SLURM_GPUS_ON_NODE:-1}"

check_and_resubmit() {
    if [ -f "$OUTPUT_DIR/final.pt" ]; then
        echo "Training complete; reached total_steps=$TOTAL_STEPS, final.pt written."
        exit 0
    fi

    echo "final.pt not found in $OUTPUT_DIR; checking for progress to resume from."
    AFTER_CKPT=$(latest_checkpoint "$OUTPUT_DIR")
    if [ -z "$AFTER_CKPT" ]; then
        echo "No checkpoint found in $OUTPUT_DIR at all; treating this as a real failure, NOT resubmitting. Check logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err." >&2
        exit 1
    fi
    AFTER_STEP=$(basename "$AFTER_CKPT" | sed -E 's/step_([0-9]+)\.pt/\1/')
    if [ "$AFTER_STEP" -le "$BEFORE_STEP" ]; then
        echo "Latest checkpoint step ($AFTER_STEP) did not advance past this run's own starting point ($BEFORE_STEP); no real progress was made, NOT resubmitting (likely a persistent crash). Check logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err." >&2
        exit 1
    fi

    TIME_LIMIT=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'TimeLimit=\K\S+')
    CPUS_PER_TASK=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'CPUs/Task=\K\S+')
    PARTITION=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'Partition=\K\S+')

    echo "Progress made this run: step $BEFORE_STEP -> $AFTER_STEP (of $TOTAL_STEPS). Resubmitting from $AFTER_CKPT..."
    sbatch --partition="$PARTITION" --gres=gpu:"$NUM_GPUS" --time="$TIME_LIMIT" --cpus-per-task="$CPUS_PER_TASK" jobs/pretrain/oov/pretraining.sh "${ORIG_ARGS[@]}" --resume-from "$AFTER_CKPT"
    SBATCH_EXIT=$?
    if [ "$SBATCH_EXIT" -ne 0 ]; then
        echo "Resubmission via sbatch failed (exit $SBATCH_EXIT); resume manually with:" >&2
        echo "  sbatch --partition=$PARTITION --gres=gpu:$NUM_GPUS --time=$TIME_LIMIT --cpus-per-task=$CPUS_PER_TASK jobs/pretrain/oov/pretraining.sh ${ORIG_ARGS[*]} --resume-from $AFTER_CKPT" >&2
        exit 1
    fi
    echo "Resubmitted successfully."
    exit 0
}

on_term() {
    echo "Received SIGTERM ($((180))s from --signal=B:TERM@180); stopping training and resubmitting early."
    kill -TERM "$CHILD_PID" 2>/dev/null
    wait "$CHILD_PID" 2>/dev/null
    check_and_resubmit
}
trap on_term TERM

echo "Starting pretraining with $NUM_GPUS GPU(s), args: $@ --shard-dir $TRAIN_SHARD_DIR"
if [ "$NUM_GPUS" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NUM_GPUS" -m systems.pretraining.oov.cli "$@" --shard-dir "$TRAIN_SHARD_DIR" &
else
    python3 -m systems.pretraining.oov.cli "$@" --shard-dir "$TRAIN_SHARD_DIR" &
fi
CHILD_PID=$!
wait "$CHILD_PID"
check_and_resubmit
