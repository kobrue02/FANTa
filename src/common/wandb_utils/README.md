# wandb_utils

Weights & Biases logging.

| File | Contents |
|---|---|
| `naming.py` | run names, tags and ids |
| `run_logging.py` | logging helpers |
| `tracking.py` | starts runs |
| `registry.py` | saved list of run ids |

## Run names

`<exp>.<stage>.<kind>[.<settings>][.s<seed>][.slurm<jobid>]`

Example: `v1.1.dec.tkfanta-lm3-af0.5.s0` is a model trained on a FANTa tokenizer with seed 0.

The setting codes are listed in `FACTOR_CODES` in `naming.py`.

## Run status

```bash
export PYTHONPATH=src
python -m experiments runs --manifest configs/experiments/aligned_v3.yml
python -m scripts.analysis.wandb_pull --registry output/experiments/aligned_v3/wandb_runs.jsonl
python -m scripts.analysis.wandb_pull --ids fanta/3fa9c1d2
```
