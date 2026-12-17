#!/bin/bash
#SBATCH --job-name=exp_job
#SBATCH --partition=gpu_a100_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Runs the commands of ONE experiment-driver job: sbatch [opts] jobs/experiments/run.sh <script.sh>
SCRIPT=$1
if [ -z "$SCRIPT" ] || [ ! -f "$SCRIPT" ]; then
    echo "usage: sbatch jobs/experiments/run.sh <script.sh>" >&2
    exit 2
fi
if [ -z "$EXPERIMENT_NO_ENV" ]; then  # EXPERIMENT_NO_ENV=1: tests run this script off-cluster
    # under sbatch $0 is a spool copy, so use PROJECT_ROOT
    source "${PROJECT_ROOT:-/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers}/jobs/experiments/_env.sh" || { echo "cannot source _env.sh from PROJECT_ROOT=$PROJECT_ROOT" >&2; exit 1; }
    uv sync || echo "WARNING: uv sync failed; continuing with the existing venv" >&2
    mkdir -p logs
fi
echo "experiment ${EXPERIMENT_ID:-?} manifest ${EXPERIMENT_MANIFEST_HASH:-?} job ${SLURM_JOB_NAME:-local} script $SCRIPT"
bash "$SCRIPT"
