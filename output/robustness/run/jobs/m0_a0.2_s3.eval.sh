#!/bin/bash
# robustness run m0_a0.2_s3: tokenizer eval (the manifest's tok_eval command)
set -euo pipefail
mkdir -p output/results/robustness/tok_eval
export SPEC_CACHE_DIR=${SPEC_CACHE_DIR:-${B}/exp/aligned_v1/spec_cache}
python3 src/evaluate.py fanta --checkpoint checkpoints/robustness/seg/m0_a0.2_s3.pt --eval-data-source spec --spec configs/data/mix_mid.yml --eval-parts bouquet_test,flores_devtest,mix_heldout --vocab-size 50000 --device cuda --output output/results/robustness/tok_eval/m0_a0.2_s3.json --result-key m0_a0.2_s3 --run-name robustness.tokeval.m0_a0.2_s3 --use-wandb --wandb-project fanta --morphology-gold-dir data/morphology_gold_ext_plus --morphology-protocol heldout --morphscore --morphscore-gold-dir data/morphology_gold_ext_plus --morphscore-protocol heldout --morphscore-sources morphscore_ud
