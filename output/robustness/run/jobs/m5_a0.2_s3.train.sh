#!/bin/bash
# robustness run m5_a0.2_s3: segmenter training (the manifest's command, seed 3, overrides none)
set -euo pipefail
mkdir -p checkpoints/robustness/seg vocab_out/robustness/seg
export SPEC_CACHE_DIR=${SPEC_CACHE_DIR:-${B}/exp/aligned_v1/spec_cache}
python3 src/train.py fanta -c output/robustness/run/configs/seg_m5_a0.2_s3.yml --output-dir checkpoints/robustness/seg/m5_a0.2_s3.pt --vocab-out vocab_out/robustness/seg/m5_a0.2_s3_vocab.json --vocab-stats-out vocab_out/robustness/seg/m5_a0.2_s3_vocab_stats.json --run-name robustness.m5_a0.2_s3 --use-wandb --wandb-project fanta
