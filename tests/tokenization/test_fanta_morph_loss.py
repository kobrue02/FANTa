"""The held-out morphology word list is unchanged."""

import gzip
import json

from systems.tokenization.fanta import morph_loss


def test_heldout_word_list_matches_the_split_behind_the_reported_results():
    with gzip.open(morph_loss.HELDOUT_FILE, "rt", encoding="utf-8") as f:
        words = json.load(f)
    assert len(words) == 92 and sum(len(v) for v in words.values()) == 137_946
