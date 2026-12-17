# Figures: public tokenizers only

These figures show only public tokenizers. They leave out FANTa and the baselines we retrained. They are for the token tax chapter.

Run from the repo root:

```bash
PYTHONPATH=src python3 -m scripts.figures.generate_tikz_figures \
    --input output/results/all_tokenizers_comparison.json --output-dir output/figures/tikz_token_tax \
    --exclude "flexitokens,fanta" \
    --exclude-reproduced-baselines \
    --csv-out output/results/full_per_language_detail_token_tax_only.csv \
    --data-prefix figures/tikz_token_tax --unk-share output/results/unk_share.json
```

## Indigenous panel

15 languages with complex word forms, compared with English or Spanish. See `common/data/indigenous/panel.py`.

```bash
PYTHONPATH=src python3 -m scripts.figures.generate_tikz_figures \
    --input output/results/indigenous_panel_comparison_with_claude.json \
    --output-dir output/figures/tikz_token_tax/indigenous_panel \
    --indigenous-panel \
    --exclude "flexitokens,fanta" \
    --exclude-reproduced-baselines \
    --data-prefix figures/tikz_token_tax/indigenous_panel
```

See `../tikz/README.md` for layout and LaTeX use.
