#!/bin/bash
# Submits the token-budget ablation (configs/pretrain/ablation_tokens/): bash jobs/pretrain/submit_ablation_tokens.sh [8|16|24]

export SBATCH_EXCLUDE=uc3n071,uc3n078,uc3n079
ONLY=${1:-}
C=configs/pretrain/ablation_tokens
declare -A BPE_TIME=([8]=05:00:00 [16]=09:00:00 [24]=14:00:00)
declare -A FANTA_TIME=([8]=07:00:00 [16]=13:00:00 [24]=19:00:00)

for b in 8 16 24; do
    [ -n "$ONLY" ] && [ "$ONLY" != "$b" ] && continue
    sbatch --job-name=abl_bpe_t$b --partition=gpu_h100 --gres=gpu:4 --cpus-per-task=32 --time=${BPE_TIME[$b]} \
        jobs/pretrain/pretraining.sh -c $C/medium_bpe128k_t$b.yml
    sbatch --job-name=abl_fanta_t$b --partition=gpu_h100 --gres=gpu:4 --cpus-per-task=32 --time=${FANTA_TIME[$b]} \
        jobs/pretrain/oov/pretraining.sh -c $C/medium_fanta_oov_m5_a0.2_t$b.yml
done
