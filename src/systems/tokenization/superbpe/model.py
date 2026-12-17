"""SuperBPE: byte-level BPE whose later merges may cross word boundaries."""

import json
import os
from collections import Counter, defaultdict

from common.utils import bytes_utils
from common.utils import atomic_io
from systems.tokenization.superbpe import helpers


def _fit_merges(
    sequences: list[list[int]],
    weights: list[int],
    num_merges: int,
    id_to_bytes: helpers.IdToBytes,
    next_id: int,
    log_prefix: str | None = None,
    log_every: int = 500,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 1000,
) -> list[helpers.Merge]:
    """Fitting loop of both stages; modifies sequences and id_to_bytes in place and returns the merges."""

    def seq_pairs(seq: list[int]) -> list[helpers.Pair]:
        return list(zip(seq, seq[1:]))

    merges: list[helpers.Merge] = []
    resumed_sequences, resumed_merges = helpers.load_merge_checkpoint(checkpoint_path)
    if resumed_sequences is not None:
        # Reject a checkpoint from a different corpus or config.
        if len(resumed_sequences) != len(weights) or len(resumed_merges) > num_merges:
            raise ValueError(
                f"{checkpoint_path}: checkpoint doesn't match this run "
                f"({len(resumed_sequences)} sequences / {len(resumed_merges)} merges saved, "
                f"expected {len(weights)} sequences / at most {num_merges} merges); "
                "looks like it belongs to a different corpus or --vocab-size; delete it "
                "if you're intentionally starting a different experiment."
            )
        sequences[:] = resumed_sequences
        merges = resumed_merges
        for pair, new_id in merges:
            a, b = pair
            id_to_bytes[new_id] = id_to_bytes[a] + id_to_bytes[b]
        next_id += len(merges)
        if log_prefix:
            print(f"[superbpe] {log_prefix}: resuming from checkpoint at merge {len(merges)}/{num_merges}")

    pair_counts: Counter[helpers.Pair] = Counter()
    pair_seqs = defaultdict(set)
    for idx, (seq, w) in enumerate(zip(sequences, weights)):
        for pair in seq_pairs(seq):
            pair_counts[pair] += w
            pair_seqs[pair].add(idx)

    for step in range(len(merges), num_merges):
        if log_prefix and log_every and step % log_every == 0:
            print(f"[superbpe] {log_prefix}: merge {step}/{num_merges}")
        # Drop used-up pairs to keep pair_counts small.
        pair_counts = Counter({p: c for p, c in pair_counts.items() if c > 0})
        if not pair_counts:
            break
        best_count = max(pair_counts.values())
        # Deterministic tie-break, so no seed is needed.
        pair = min(p for p, c in pair_counts.items() if c == best_count)

        new_id = next_id
        next_id += 1
        a, b = pair
        id_to_bytes[new_id] = id_to_bytes[a] + id_to_bytes[b]
        merges.append((pair, new_id))

        affected = list(pair_seqs.pop(pair, ()))
        for idx in affected:
            seq = sequences[idx]
            w = weights[idx]
            for p in seq_pairs(seq):
                pair_counts[p] -= w
                pair_seqs[p].discard(idx)
            new_seq = helpers.apply_one_merge(seq, pair, new_id)
            sequences[idx] = new_seq
            for p in seq_pairs(new_seq):
                pair_counts[p] += w
                pair_seqs[p].add(idx)

        # Saved after the sequences reflect this merge.
        if checkpoint_path and checkpoint_every and len(merges) % checkpoint_every == 0:
            helpers.save_merge_checkpoint(checkpoint_path, sequences, merges)

    # The checkpoint of a finished stage is stale.
    if checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    return merges


def fit_superbpe(
    sentences: list[str | bytes],
    vocab_size: int,
    transition_fraction: float = 0.8,
    verbose: bool = False,
    checkpoint_dir: str | None = None,
    checkpoint_every: int = 1000,
) -> "SuperBPEModel":
    """Fits SuperBPE on raw sentences: Stage 1 merges within words, Stage 2 across them."""
    id_to_bytes = {i: bytes([i]) for i in range(256)}
    total_merges = max(0, vocab_size - 256)
    stage1_merges = round(transition_fraction * total_merges)
    stage2_merges = total_merges - stage1_merges
    stage1_ckpt = os.path.join(checkpoint_dir, "stage1_checkpoint.json") if checkpoint_dir else None
    stage2_ckpt = os.path.join(checkpoint_dir, "stage2_checkpoint.json") if checkpoint_dir else None
    stage1_result_path = os.path.join(checkpoint_dir, "stage1_result.json") if checkpoint_dir else None
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    cached_stage1 = None
    if stage1_result_path and os.path.exists(stage1_result_path):
        with open(stage1_result_path) as f:
            cached_stage1 = [(tuple(pair), new_id) for pair, new_id in json.load(f)["merges"]]
        if len(cached_stage1) != stage1_merges:
            raise ValueError(
                f"{stage1_result_path}: cached stage 1 result has {len(cached_stage1)} merges, "
                f"expected {stage1_merges} for this --vocab-size/transition-fraction; looks like "
                "it belongs to a different experiment; delete it if intentionally starting one."
            )

    if cached_stage1 is not None:
        stage1_merges_list = cached_stage1
        for pair, new_id in stage1_merges_list:
            a, b = pair
            id_to_bytes[new_id] = id_to_bytes[a] + id_to_bytes[b]
    else:
        word_counts: Counter[bytes] = Counter()
        for sent in sentences:
            word_counts.update(helpers.pretokenize(sent))
        words = list(word_counts.keys())
        word_weights = [word_counts[w] for w in words]
        word_seqs = [list(w) for w in words]

        stage1_merges_list = _fit_merges(
            word_seqs, word_weights, stage1_merges, id_to_bytes, next_id=256,
            log_prefix="stage1 (within-word)" if verbose else None,
            checkpoint_path=stage1_ckpt, checkpoint_every=checkpoint_every,
        )
        if stage1_result_path:
            atomic_io.write_json(stage1_result_path, {"merges": [[list(pair), new_id] for pair, new_id in stage1_merges_list]}, tmp_suffix=".tmp")

    stage1_merge_info = {
        pair: (rank, new_id) for rank, (pair, new_id) in enumerate(stage1_merges_list)
    }

    sentence_counts = Counter(bytes_utils.to_bytes(s) for s in sentences)
    sentences_unique = list(sentence_counts.keys())
    sentence_weights = [sentence_counts[s] for s in sentences_unique]
    sentence_seqs = []
    for sent in sentences_unique:
        flat = []
        for chunk in helpers.pretokenize(sent):
            flat.extend(helpers.bpe_encode(list(chunk), stage1_merge_info))
        sentence_seqs.append(flat)

    next_id = 256 + len(stage1_merges_list)
    stage2_merges_list = _fit_merges(
        sentence_seqs, sentence_weights, stage2_merges, id_to_bytes, next_id=next_id,
        log_prefix="stage2 (superword)" if verbose else None,
        checkpoint_path=stage2_ckpt, checkpoint_every=checkpoint_every,
    )

    # The fit succeeded, so the Stage 1 result is stale.
    if stage1_result_path and os.path.exists(stage1_result_path):
        os.remove(stage1_result_path)

    return SuperBPEModel(
        merges=stage1_merges_list + stage2_merges_list,
        id_to_bytes=id_to_bytes,
        num_stage1_merges=len(stage1_merges_list),
    )


class SuperBPEModel:
    """Ordered merge list plus the bytes of each symbol id."""

    def __init__(self, merges: list[helpers.Merge], id_to_bytes: helpers.IdToBytes, num_stage1_merges: int = 0) -> None:
        self.merges = merges  # learned order is the encoding priority
        self.id_to_bytes = id_to_bytes
        self.num_stage1_merges = num_stage1_merges  # for reporting only
        self._merge_info: helpers.MergeInfo = {
            pair: (rank, new_id) for rank, (pair, new_id) in enumerate(merges)
        }

    def num_parameters(self) -> int:
        return len(self.merges)

    def encode_ids(self, raw: str | bytes) -> list[int]:
        """Encodes str or bytes into symbol ids."""
        return helpers.bpe_encode(list(bytes_utils.to_bytes(raw)), self._merge_info)

    def encode_spans(self, raw: str | bytes) -> list[bytes]:
        """Splits a str or bytes sequence into byte spans."""
        return [self.id_to_bytes[i] for i in self.encode_ids(raw)]
