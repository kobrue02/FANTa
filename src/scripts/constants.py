"""Paths of the final models and result directories, and the resource-level groupings."""

FINAL_FANTA_TOKENIZER = "checkpoints/exp/aligned_v3/seg/m5_a0.2_s0.pt"
FINAL_FANTA_VOCAB = "vocab_out/exp/aligned_v3/final/m5_a0.2_128k.json"
BOUQUET_STEMS = "src/common/data/keysets/bouquet_test_stems.txt"
EVAL_2P6B_DIR = "output/results/eval_2p6b"

LEVELS = range(6)
LOW_LEVELS, HIGH_LEVELS = (0, 1, 2), (3, 4, 5)
