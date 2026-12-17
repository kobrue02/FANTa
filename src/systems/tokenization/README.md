# systems/tokenization

FANTa and the tokenizers it is compared with.

| Folder | Tokenizer |
|---|---|
| `fanta/` | FANTa, which learns where to cut bytes |
| `manta/` | MANTA, the model FANTa builds on |
| `bpe/`, `superbpe/`, `parity_bpe/` | BPE baselines |
| `vocab_alloc/`, `fair_vocab/` | build FANTa's vocabulary |
| `blt/`, `hf_frontier/`, `claude_tokenizer/` | outside tokenizers, evaluation only |
| `common/` | shared code |

See the options for training and evaluation:

```bash
python src/train.py fanta --help
python src/evaluate.py fanta --help
```
