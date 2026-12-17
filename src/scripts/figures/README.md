# figures

Thesis figures and tables. Run from the repo root with `export PYTHONPATH=src`.

```bash
# rebuild the result tables
bash src/scripts/figures/reproduce_results_tables.sh

# run as python -m scripts.figures.<name>
python -m scripts.figures.generate_benchmark_by_level [--summary]
python -m scripts.figures.generate_fanta_cost_figure
python -m scripts.figures.generate_language_membership_table
python -m scripts.figures.generate_lm_gap_by_level
python -m scripts.figures.generate_lm_per_language_figure
python -m scripts.figures.generate_morph_loss_curve
python -m scripts.figures.generate_resource_level_tables
python -m scripts.figures.generate_training_data_by_level [--render-only]
python -m scripts.figures.generate_vocab_size_oov
python -m scripts.figures.generate_whole_word_table
python -m scripts.figures.generate_tikz_figures --input RESULTS.json --output-dir DIR

python -m scripts.figures.generate_lm_val_curves collect
python -m scripts.figures.generate_lm_val_curves render
python -m scripts.figures.generate_robustness_figures {seeds,bootstrap,flores,decomposition}
python -m scripts.figures.generate_scaling_ablation collect --run TOKENIZER,TOKENS,JSON --out FILE.csv
python -m scripts.figures.generate_scaling_ablation render --results FILE.csv --output-dir DIR

# tools
python -m scripts.figures.check_style [--all]
python -m scripts.figures.contact_sheet --project THESIS_DIR
python -m scripts.figures.retarget_data_paths
```

`contact_sheet` needs `tectonic` installed.
