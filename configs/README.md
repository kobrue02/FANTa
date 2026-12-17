# Configs

Each YAML file configures one step.

| Folder | Step | Code |
|---|---|---|
| `train_tokenizer/` | tokenizer training | `src/train.py <tokenizer>` |
| `pretrain/` | model training | `systems.pretraining.cli`, `systems.pretraining.oov.cli` |
| `eval/` | evaluation | `src/evaluate.py`, `systems.pretraining.cli_lm_eval` |
| `data/` | which data each role uses | `common.data.spec` |
| `experiments/` | experiment manifests (`aligned_v3.yml` is final) | `src/experiments` |
| `sweeps/` | hyperparameter sweeps | W&B |

Pass a file with `-c`. Keys are flag names with underscores (`vocab_size` for `--vocab-size`). Command line flags override the file.

```bash
PYTHONPATH=src python src/train.py bpe -c configs/train_tokenizer/bpe_spec_128k.yml --vocab-size 64000
```
