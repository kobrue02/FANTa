# Figures: all tokenizers, with FANTa

These figures include public tokenizers, retrained baselines and FANTa. They are for the results chapter.

Run from the repo root:

```bash
PYTHONPATH=src python3 -m scripts.figures.generate_tikz_figures \
    --input output/results/all_tokenizers_comparison.json --output-dir output/figures/tikz_with_fanta \
    --exclude "flexitokens" \
    --csv-out output/results/full_per_language_detail_with_fanta.csv \
    --data-prefix figures/tikz_with_fanta --unk-share output/results/unk_share.json
```

## Indigenous panel

```bash
PYTHONPATH=src python3 -m scripts.figures.generate_tikz_figures \
    --input output/results/indigenous_panel_comparison_with_claude.json \
    --output-dir output/figures/tikz_with_fanta/indigenous_panel \
    --indigenous-panel \
    --exclude "flexitokens" \
    --data-prefix figures/tikz_with_fanta/indigenous_panel
```

See `../tikz/README.md` for layout and LaTeX use.
