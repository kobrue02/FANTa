---
license: {{LICENSE}}
language: {{LANGUAGE_CODES}}
library_name: custom
pipeline_tag: text-generation
tags:
  - multilingual
  - tokenizer
  - byte-level
  - fairness
---

# FANTA 2.6B

A base language model (2.6B non-embedding parameters, 3.2B in total with the untied input and output embeddings and the byte modules) trained on 107 languages with FANTA, a learned multilingual tokenizer that allocates its
vocabulary fairly across languages and spells out-of-vocabulary text through a byte decoder instead of falling back to
fragments. It is released with a BPE model of the same architecture trained on the same text (`{{BPE_REPO}}`) so the two can be compared.

This is a base model for research. It has no instruction tuning, it hallucinates freely, and its quality varies a lot between
languages (see Evaluation and Limitations).

## How to load it

The model is not a `transformers` architecture. It needs the code of the thesis repository (`{{CODE_REPO}}`, commit `{{CODE_COMMIT}}`):

```python
from scripts.release import export_hf
from systems.pretraining.oov import cli_generate

model, config = export_hf.load_exported("path/to/this/repo", device="cuda")
adapter = export_hf.load_adapter("path/to/this/repo", config, device="cuda")
print(cli_generate.generate_text(model, adapter, config["oov_id"], config["oov_bytes_cap"], "Die Wochentage sind Montag,",
                                 max_new_tokens=40, temperature=0.5, top_k=40, device="cuda"))
```

Weights are stored in {{DTYPE}}. There is no KV cache in the reference generation code, so generation is slow.

## Tokenizer

{{TOKENIZER_SUMMARY}}

In short:

- **Learned tokenization.** A tokenizer model is trained to split text into a 128k vocabulary of spans, instead of merging by frequency as BPE does.
- **Fair vocabulary allocation.** The vocabulary budget is shared across the 107 languages so that low-resource languages are not left with a few
  short fragments. ({{ALLOCATION_DETAIL}})
- **Lexicon-biased tokenization.** Tokenization is biased towards real words from per-language lexicons. ({{LEXICON_DETAIL}})
- **Hybrid byte-spelled OOV spans.** Text outside the vocabulary becomes an out-of-vocabulary span of at most {{SPAN_CAP}} bytes. The model
  reads it through a small byte encoder and writes it through a byte decoder, so nothing is replaced by an unknown token and the loss
  stays a lossless bits-per-byte number that is comparable to BPE.

Files: `vocab.json` (the span vocabulary), `segmenter.pt` (the tokenizer model).

## Training

- Data: {{DATA_DESCRIPTION}}
- Text: the same text as the BPE model ({{BPE_TOKENS}} BPE tokens). FANTA's trunk saw {{FANTA_TOKENS}} tokens for it ({{TOKEN_RATIO}} fewer), because its tokenizer compresses better.
- Model: {{ARCH_DESCRIPTION}}; {{PARAM_TABLE}}
- Optimisation: {{OPTIM_DESCRIPTION}}

## Evaluation

All numbers are from the final checkpoints. Bits per byte is the model's negative log-likelihood divided by the UTF-8 bytes of the held-out text,
so it compares models with different tokenizers. Lower is better.

### Held-out bits per byte

{{BPB_SUMMARY_TABLE}}

Fairness here is the Gini coefficient of the per-language bits per byte (0 = every language equally well modelled) and the ratio of the worst
language to the best.

{{BPB_NOTES}}

<details>
<summary>Per-language bits per byte ({{N_LANGUAGES}} languages)</summary>

{{BPB_LANGUAGE_TABLE}}

</details>

### Downstream tasks

{{LM_EVAL_TABLE}}

Few-shot log-likelihood tasks from `lm-evaluation-harness` ({{LM_EVAL_SETTINGS}}). Most of them are close to chance at this scale; BLiMP is the
informative one. Chance levels: {{CHANCE_LEVELS}}.

## Limitations

- Base model: no instruction following, no safety tuning. Outputs can be false, offensive or nonsensical.
- {{LANGUAGE_GAP_NOTE}}
- {{HELDOUT_NOTE}}
- The model reads and writes out-of-vocabulary text through the byte decoder, which makes generation of rare words open-ended; spellings of invented names are not stable.
- The reference code has no KV cache, and the model is not available in `transformers` format.

## Citation

{{CITATION}}
