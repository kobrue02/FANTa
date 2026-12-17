#!/bin/bash
# Invoked by `wandb agent` as the sweep config's command; not run directly (submit fanta_sweep_agent.sh).
set -euo pipefail

RUN_ID="${WANDB_RUN_ID:-standalone_$$}"

python3 src/train.py fanta \
    -c "${SWEEP_BASE:-configs/train_tokenizer/fanta_spec_sweep_base.yml}" \
    --output-dir "checkpoints/fanta_sweep_${RUN_ID}.pt" \
    --vocab-out "vocab_out/fanta_sweep_${RUN_ID}_vocab.json" \
    --vocab-stats-out "vocab_out/fanta_sweep_${RUN_ID}_vocab_stats.json" \
    --run-name "fanta_sweep_${RUN_ID}" \
    ${SPEC_CACHE_DIR:+--spec-cache-dir "$SPEC_CACHE_DIR"} \
    ${SPEC_CACHE_FALLBACK:+--spec-cache-fallback} \
    "$@"
