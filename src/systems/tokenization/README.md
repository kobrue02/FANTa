# systems/tokenization

FANTA and the tokenizers it is compared with.

| Folder | Tokenizer |
|---|---|
| `fanta/` | FANTA, which learns where to cut bytes |
| `manta/` | MANTA, the model FANTA builds on |
| `bpe/`, `superbpe/`, `parity_bpe/` | BPE baselines |
| `vocab_alloc/`, `fair_vocab/` | build FANTA's vocabulary |
| `blt/`, `hf_frontier/`, `claude_tokenizer/` | outside tokenizers, evaluation only |
| `common/` | shared code |

See the options for training and evaluation:

```bash
python src/train.py fanta --help
python src/evaluate.py fanta --help
```
