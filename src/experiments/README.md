# experiments

Runs a whole experiment as SLURM jobs from one config file.

The final config is `configs/experiments/aligned_v3.yml`. Its saved state is in `output/experiments/aligned_v3/`.

## Commands

Run on the cluster login node from the repo root. Without `--manifest`, the script uses `aligned_v1.yml`.

```bash
bash jobs/experiments/run_all.sh --manifest configs/experiments/aligned_v3.yml --dry-run
bash jobs/experiments/run_all.sh --manifest configs/experiments/aligned_v3.yml --stage 1

export PYTHONPATH=src
python -m experiments status --manifest configs/experiments/aligned_v3.yml
python -m experiments decide --manifest configs/experiments/aligned_v3.yml --gate G1 [--apply]
```

`run_all.sh` always accepts config changes made after a run started. With `python -m experiments`, add `--accept-manifest-change`.

## Stages

| Stage | Work |
|---|---|
| `0a` | search tokenizer settings |
| `0b` | build vocabularies and data for the best ones |
| `1` | train mid-size models and evaluate them |
| `2` | repeat with more seeds and remove single parts |
| `vs_sweep` | optional vocabulary size test |

You pick the winners between stages with `decide` (gates `G0a_i`, `G0a`, `G0b`, `G1`).

## Files

| Path | Contents |
|---|---|
| `cli.py` | commands |
| `graph.py`, `gates.py`, `state.py` | job order, winner rules, saved state |
| `config/` | config loading and generated configs |
| `slurm/` | job commands and submission |
| `reports/` | result summaries |
