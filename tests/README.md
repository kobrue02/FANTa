# tests

Small offline tests. They need no GPU, network or cluster.

```bash
uv run pytest
uv run pytest tests/tokenization
```

| Folder | Tests |
|---|---|
| `common/` | CI test groups, UTF-8 snapping |
| `data/`, `data_spec/` | data preparation, data specs, cache |
| `tokenization/` | tokenizers |
| `pretraining/` | model training |
| `experiments/` | experiment driver, with a fake job submitter |
| `scripts/` | scripts, figures, model export |
