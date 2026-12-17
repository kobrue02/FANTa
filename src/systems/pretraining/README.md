# systems/pretraining

Trains language models on tokenized text.

1. `data_prep.py` tokenizes text into files.
2. `train.py` trains the model on them.
3. `cli_lm_eval.py` evaluates it.

| Path | Contents |
|---|---|
| `cli.py`, `train.py` | training for BPE and other fixed vocabularies |
| `oov/` | training and evaluation for FANTA, which can spell unknown words byte by byte |
| `model.py`, `model_configs.py` | model and sizes (`xl` is the 2.6B model) |
| `tokenizer_adapter.py` | one interface for all tokenizers |
| `lm_eval_adapter.py`, `lm_eval_tasks/` | evaluation tasks |
| `common/` | shared code |
