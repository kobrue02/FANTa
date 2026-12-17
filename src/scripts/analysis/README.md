# analysis

Statistics about the results. Run from the repo root with `export PYTHONPATH=src`.

In the commands below, `$T` stands for `--fanta-ckpt F --fanta-vocab V --bpe B`.

```bash
# no tokenizer needed
python -m scripts.analysis.audit_result_origin [--only-stale]
python -m scripts.analysis.fetch_training_budget
python -m scripts.analysis.gap_by_language --fanta F.json --bpe B.json
python -m scripts.analysis.nosplit_vs_fanta_by_level
python -m scripts.analysis.resource_level_downstream
python -m scripts.analysis.resource_level_tables [--out FILE]
python -m scripts.analysis.training_data_by_source [--spec SPEC]

# where tokenizers cut
python -m scripts.analysis.char_boundary_cuts [--output FILE]
python -m scripts.analysis.final_word_cuts $T
python -m scripts.analysis.sentence_edge_effect $T
python -m scripts.analysis.whole_word_spans $T
python -m scripts.analysis.tokenizer_controls --fanta-ckpt F
python -m scripts.analysis.tokenizer_diagnostics --fanta-ckpt F

# unknown words and examples
python -m scripts.analysis.heldout_token_stats $T
python -m scripts.analysis.oov_context_effect $T
python -m scripts.analysis.tokenization_examples rank $T
```
