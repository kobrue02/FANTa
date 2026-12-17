# FANTa: Fair Adaptive Neural Tokenization

Code for the master's thesis *Fairness-Aware Byte-Level Tokenization*. FANTa is a tokenizer that learns where to split text. Its goal is a similar token count for every language. The thesis text is in a separate repository.

## Folders

| Path | Contents |
|---|---|
| `src/common/` | shared data loading, metrics and logging |
| `src/systems/tokenization/` | FANTa and the tokenizers it is compared with |
| `src/systems/pretraining/` | data preparation, model training and evaluation |
| `src/experiments/` | runs the full experiment from a manifest |
| `src/scripts/` | analysis, figures, tables and release tools |
| `configs/` | YAML configs |
| `jobs/` | SLURM scripts for bwUniCluster 3.0 |
| `tests/` | tests (offline, no GPU) |
| `release/` | Hugging Face model card |
| `output/` | results and figures used in the thesis |

## Setup

You need Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Usage

```bash
# train a tokenizer (fanta, manta, bpe, superbpe, parity_bpe)
PYTHONPATH=src python src/train.py fanta -c configs/train_tokenizer/fanta_spec_morph3.yml

# evaluate it on the test set
PYTHONPATH=src python src/evaluate.py fanta --checkpoint checkpoints/fanta.pt --eval-data-source bouquet_test

# preview the final experiment (see src/experiments/README.md)
bash jobs/experiments/run_all.sh --manifest configs/experiments/aligned_v3.yml --dry-run
```

The scripts in `jobs/` use fixed cluster paths. Change them to run elsewhere.
