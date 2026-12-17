#!/bin/bash
# Harvests the 128k vocab of grid cells that skipped the finalist stage and runs the post-harvest OOV eval.
# Login node, repo root: bash jobs/prep/oov_share_cells.sh m0_a0.5 m10_a0.2 m10_a0.5
set -euo pipefail
B=${B:-/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers}
SPEC=configs/data/mix_mid.yml
CK=checkpoints/exp/aligned_v3/seg
VOCAB=vocab_out/exp/aligned_v3/final
RES=output/results/exp/aligned_v3/postharvest
mkdir -p "$B/exp/aligned_v3/harvest" "$VOCAB" "$RES" logs/exp/aligned_v3 "$B/exp/aligned_v3/oov_cells"
for cell in "$@"; do
    [ -f "$CK/${cell}_s0.pt" ] || { echo "missing tokenizer $CK/${cell}_s0.pt" >&2; exit 1; }
    mom=${cell#m}; mom=${mom%%_*}; af=${cell##*_a}
    h=$(sbatch --parsable jobs/prep/extract_fanta_vocab.sh --spec $SPEC --checkpoint "$CK/${cell}_s0.pt" --cache-dir "$B/harvest_cache" \
        --vocab-size 128000 --vocab-out "$VOCAB/${cell}_128k.json" --vocab-stats-out "$VOCAB/${cell}_128k_stats.json" \
        --save-token-freq "$B/exp/aligned_v3/harvest/${cell}_token_freq.pkl" --run-name "aligned_v3.0b.harvest.tkfanta-lm${mom}-af${af}.s0" \
        --use-wandb --wandb-project fanta)
    script="$B/exp/aligned_v3/oov_cells/${cell}_oov_eval.sh"
    cat > "$script" <<EOF
#!/bin/bash
set -euo pipefail
mkdir -p $RES
python3 src/evaluate.py fanta --checkpoint $CK/${cell}_s0.pt --eval-data-source spec --spec $SPEC --eval-parts mix_heldout --vocab-size 50000 --device cuda --output $RES/${cell}.json --result-key ${cell} --run-name aligned_v3.0b.oovshare.tkfanta-lm${mom}-af${af}.s0 --use-wandb --wandb-project fanta --vocab-json $VOCAB/${cell}_128k.json
EOF
    e=$(sbatch --parsable --dependency=afterok:$h --time=06:00:00 --job-name="oov_eval_${cell}" jobs/experiments/run.sh "$script")
    echo "$cell: harvest $h -> oov_eval $e"
done
