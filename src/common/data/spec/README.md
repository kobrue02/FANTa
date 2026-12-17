# data specs

A data spec is a YAML file that says which data is used for what. The specs are in `configs/data/`. Tokenizer training requires one (`--data-spec`).

## Commands

```bash
export PYTHONPATH=src
python -m common.data.spec.loader validate --spec configs/data/mix_mid.yml
python -m common.data.spec.loader describe --spec configs/data/mix_mid.yml
python -m common.data.spec.loader hash --spec configs/data/mix_mid.yml
python -m common.data.spec.loader skip-json --spec configs/data/mix_mid.yml --role pretrain --source fineweb2 --out skip.json

# load data once and reuse it
python -m scripts.data_prep.fill_spec_cache --spec configs/data/mix_mid.yml --cache-dir DIR

# look for sentences shared by test and training data
python -m scripts.data_prep.check_spec_content_overlap --spec configs/data/mix_mid.yml --out overlap.json
```

The overlap check needs network access and an `HF_TOKEN` that can read the gated FLORES+, BOUQuET and OLDI datasets.

## Roles

| Role | Use |
|---|---|
| `tokenizer_train_text` | main tokenizer training text |
| `tokenizer_train_anchor` | translated text for the fairness loss |
| `vocab_harvest` | building the vocabulary |
| `tokenizer_eval` | tokenizer testing |
| `tuning_dev` | tuning only |
| `pretrain` | language model training |
| `heldout` | language model testing |

The first 500 documents per language are reserved for testing. Training starts after them.

## Files

| File | Contents |
|---|---|
| `schema.py` | spec format |
| `catalog.py` | allowed data sources |
| `checks.py` | validation |
| `loader.py` | loading |
| `cache.py` | saved copies of loaded data |
| `heldout.py` | test data ranges |
| `shards_meta.py` | records about tokenized files |

## Use in code

```python
from common.data.spec import load_spec, validate, load_role
spec = load_spec("configs/data/mix_mid.yml")
validate(spec).raise_if_errors()
data = load_role(spec, "tokenizer_train_anchor")
```

Language codes are unified when data is loaded (`common/data/languages/lang_codes.py`).
