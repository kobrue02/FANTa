#!/bin/bash
#SBATCH --job-name=combine_and_figures
#SBATCH --partition=cpu_il
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=konrad-rudolf.brueggemann@student.uni-tuebingen.de

# Regenerates output/results/all_tokenizers_comparison.json and output/figures/tikz/: sbatch jobs/combine/combine_and_generate_figures.sh

PROJECT_ROOT=/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers

module load devel/python/3.13.3-llvm-19.1
source $PROJECT_ROOT/.venv/bin/activate
cd $PROJECT_ROOT
uv sync
mkdir -p logs output/results output/figures/tikz

shopt -s nullglob
inputs=()
for f in output/results/*_comparison.json; do
    [ "$f" = "output/results/all_tokenizers_comparison.json" ] && continue
    [[ "$f" == *indigenous_panel* ]] && continue
    [ "$f" = "output/results/encoder_comparison.json" ] && continue
    inputs+=("$f")
done

if [ "${#inputs[@]}" -eq 0 ]; then
    echo "No output/results/*_comparison.json files found; nothing to combine." >&2
    exit 1
fi

echo "Backfilling token_parity_gm/token_parity_spread where missing ..."
python3 -m scripts.analysis.backfill_anchor_invariant_parity --input "${inputs[@]}"
if [ $? -ne 0 ]; then
    echo "scripts/analysis/backfill_anchor_invariant_parity.py failed." && exit 1
fi

echo "Combining ${#inputs[@]} result file(s): ${inputs[*]}"
python3 -m scripts.eval.combine_eval_results --input "${inputs[@]}" --output output/results/all_tokenizers_comparison.json
if [ $? -ne 0 ]; then
    echo "scripts/eval/combine_eval_results.py failed." && exit 1
fi

echo "Generating figures from output/results/all_tokenizers_comparison.json ..."
python3 -m scripts.figures.generate_tikz_figures --input output/results/all_tokenizers_comparison.json --output-dir output/figures/tikz
if [ $? -eq 0 ]; then
    echo "Figures regenerated under output/figures/tikz/."
else
    echo "scripts/figures/generate_tikz_figures.py failed." && exit 1
fi
