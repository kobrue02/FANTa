# common

Code shared by the other packages.

| Path | Contents |
|---|---|
| `data/` | data loading, language codes, word structure data, data specs |
| `eval/` | tokenizer metrics and evaluation |
| `training/` | learning rate schedules |
| `utils/` | config files, byte and vocabulary helpers |
| `wandb_utils/` | Weights & Biases logging |

## Commands

```bash
export PYTHONPATH=src
python -m common.data.spec.loader validate --spec configs/data/mix_mid.yml
python -m common.data.languages.lang_codes coverage [--online]
python -m common.data.morphology.coverage --gold-dir data/morphology_gold_ext
python -m common.data.morphology.gold [--extended-plus] [--max-words N]
```

Adding `--include-noncommercial` downloads data that is for research use only.
