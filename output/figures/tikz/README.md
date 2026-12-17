# Figures: public tokenizers and retrained baselines

These figures include public tokenizers and retrained baselines, but not FANTa. Each figure has its own folder.

Related folders:

- `../tikz_token_tax/`: public tokenizers only.
- `../tikz_with_fanta/`: everything, with FANTa.

## Generate

Run from the repo root:

```bash
PYTHONPATH=src python3 -m scripts.figures.generate_tikz_figures \
    --input output/results/all_tokenizers_comparison.json --output-dir output/figures/tikz \
    --exclude "flexitokens,fanta" \
    --csv-out output/results/full_per_language_detail.csv \
    --data-prefix figures/tikz --unk-share output/results/unk_share.json
```

`--data-prefix` sets the path to the `.dat` files, as LaTeX sees it.

## Folders from this command

- Figures: `spread_leaderboard/`, `landscape/`, `heatmap/`, `unk_share/`, `resource_level/`, `api_cost/`, `api_cost_relative/`
- Tables: `api_cost_pricing_table/`, `tokenizer_summary_table/`, `resource_level_table/`, `coverage_table/`, `languages_corpus_table/`

## Other folders

```bash
PYTHONPATH=src python3 -m scripts.figures.generate_fanta_cost_figure   # fanta_api_cost/
```

For `scaling_ablation/`, see `generate_scaling_ablation` in `src/scripts/figures/README.md`.

Written by hand: `fanta_architecture/`, `fanta_assignment_pipeline/`, `fanta_frontier_predictor/`, `downstream_lm_architecture/`, `downstream_lm_byte_fallback/`.

These were made by scripts that have since been removed:

| Folder | Removed script |
|---|---|
| `fanta_eval_parity_vs_eng/`, `fanta_eval_parity_vs_spa/` | `generate_fanta_eval_figures.py` |
| `spread_leaderboard_our_work_vs_other_approaches/` | `generate_scoped_leaderboards.py` |
| `pretraining_languages_table/` | `generate_pretraining_languages_table.py` |

The remaining folders have no current generator either.

## Use in LaTeX

Load `latex/house_style.sty`. It defines the colors and loads pgfplots and its libraries.

```latex
\usepackage{house_style}
```

Then `\input` the `_body.tex` file.

```latex
\begin{figure}[htbp]
  \centering
  \input{figures/tikz/landscape/fig_landscape_body.tex}
  \caption{...}
  \label{fig:landscape}
\end{figure}
```

Use a `table` environment for tables. If a figure is too wide, wrap it in `\resizebox{\linewidth}{!}{...}`.

## Reading the figures

- **Leaderboard and scatter:** show every tokenizer.
- **Heatmap:** shows only the 20 worst languages. Say this in the caption.
- **Resource level:** uses the six levels from Joshi et al. 2020. Each family shows its mean and range. FANTa has its own line.
- **API cost:** box plots per provider and resource level. Each panel has its own scale. Prices are in `_PROVIDER_PANELS` in the generator.
- **Relative API cost:** the same data, divided by the mean cost at the highest level. Use one of the two cost figures.
- **Coverage table:** languages scored per tokenizer.
- **Corpus table:** BOUQuET row counts are fixed numbers in the generator. Update them if BOUQuET changes.
- **`--csv-out`:** writes all values per tokenizer and language.
