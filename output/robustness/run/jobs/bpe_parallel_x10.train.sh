#!/bin/bash
# robustness run bpe_parallel_x10: BPE-128k on the harvest text plus the parallel anchor set (each group x10)
set -euo pipefail
mkdir -p checkpoints/robustness/bpe vocab_out/robustness/bpe
export SPEC_CACHE_DIR=${SPEC_CACHE_DIR:-${B}/exp/aligned_v1/spec_cache}
python3 src/train.py bpe -c output/experiments/aligned_v3/run/configs/ref_bpe_128k_s0.yml --output-dir checkpoints/robustness/bpe/bpe_parallel_x10.json --vocab-out vocab_out/robustness/bpe/bpe_parallel_x10_vocab.json --vocab-stats-out vocab_out/robustness/bpe/bpe_parallel_x10_vocab_stats.json --run-name robustness.bpe_parallel_x10 --use-wandb --wandb-project bpe --data-spec configs/data/mix_mid.yml --data-role vocab_harvest --data-cache-dir ${B}/harvest_cache --data-extra-role tokenizer_train_anchor --data-extra-repeat 10
