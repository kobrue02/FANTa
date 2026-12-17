#!/bin/bash
# robustness run bpe_parallel_x10: tokenizer eval
set -euo pipefail
mkdir -p output/results/robustness/tok_eval
export SPEC_CACHE_DIR=${SPEC_CACHE_DIR:-${B}/exp/aligned_v1/spec_cache}
python3 src/evaluate.py bpe --checkpoint checkpoints/robustness/bpe/bpe_parallel_x10.json --eval-data-source spec --spec configs/data/mix_mid.yml --eval-parts bouquet_test,flores_devtest,mix_heldout --vocab-size 128000 --device cpu --output output/results/robustness/tok_eval/bpe_parallel_x10.json --result-key bpe_parallel_x10 --run-name robustness.tokeval.bpe_parallel_x10 --use-wandb --wandb-project fanta --morphology-gold-dir data/morphology_gold_ext_plus --morphology-protocol heldout --morphscore --morphscore-gold-dir data/morphology_gold_ext_plus --morphscore-protocol heldout --morphscore-sources morphscore_ud
