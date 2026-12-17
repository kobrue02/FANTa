# scripts

Helper tools. Run them from the repo root:

```bash
PYTHONPATH=src python -m scripts.figures.generate_lm_gap_by_level
```

| Folder | Contents |
|---|---|
| `figures/` | thesis figures and tables, written to `output/figures/` |
| `analysis/` | statistics for the discussion chapter |
| `robustness/` | checks that the results are stable |
| `data_prep/` | vocabulary and data tools |
| `mix/` | the large training data mix and 2.6B model evaluation |
| `eval/` | merge and summarize evaluation results |
| `release/` | prepare models for Hugging Face |
