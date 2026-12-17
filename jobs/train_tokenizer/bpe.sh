#!/bin/bash
#SBATCH --job-name=bpe_train
#SBATCH --partition=cpu_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=konrad-rudolf.brueggemann@student.uni-tuebingen.de

# Byte-level BPE baseline: sbatch jobs/train_tokenizer/bpe.sh -c configs/train_tokenizer/bpe_50k.yml (env RESULT_KEY names the result)

PROJECT_ROOT=/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers
WORK_ROOT=/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers  # larger-quota scratch; see jobs/prep/pretraining_data.sh

module load devel/python/3.13.3-llvm-19.1

if [ -z "$HF_TOKEN" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi
: "${HF_TOKEN:?No HF_TOKEN; run \`huggingface-cli login\` or export HF_TOKEN}"
export HF_HOME=$WORK_ROOT/.cache/huggingface
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME"

source $PROJECT_ROOT/.venv/bin/activate
cd $PROJECT_ROOT
uv sync
mkdir -p logs checkpoints vocab_out

RESULT_KEY="${RESULT_KEY:-bpe}"
# The checkpoint is .json, not .pt.
CHECKPOINT_PATH="$PROJECT_ROOT/checkpoints/${RESULT_KEY}_${SLURM_JOB_ID}.json"
echo "Starting BPE fitting (RESULT_KEY=${RESULT_KEY}) with args: $@"
python3 src/train.py bpe \
    --use-wandb \
    --wandb-project bpe \
    --run-name "${RESULT_KEY}-slurm-${SLURM_JOB_ID}" \
    --output-dir "$CHECKPOINT_PATH" \
    --vocab-out "$PROJECT_ROOT/vocab_out/${RESULT_KEY}_vocab_${SLURM_JOB_ID}.json" \
    --vocab-stats-out "$PROJECT_ROOT/vocab_out/${RESULT_KEY}_vocab_stats_${SLURM_JOB_ID}.json" \
    "$@"

if [ $? -eq 0 ]; then
    echo "Fitting complete."
    echo "Submitting final test-set evaluation job..."
    sbatch jobs/eval/evaluate.sh bpe --checkpoint "$CHECKPOINT_PATH" --eval-data-source bouquet_test \
        --output "output/results/${RESULT_KEY}_comparison.json" --result-key "$RESULT_KEY"
else
    echo "Fitting failed." && exit 1
fi
