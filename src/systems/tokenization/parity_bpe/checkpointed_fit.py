"""The official learn_bpe outer loop with added checkpoint save and resume."""

import copy
import functools
import io
import os
import pickle
from collections import defaultdict, deque
from typing import Any

import numpy

from common.utils import atomic_io

from systems.tokenization.parity_bpe.vendor import parity_aware_learn_bpe as vendor


def _make_stats_picklable(d: Any, width: int) -> Any:
    """Replaces d's default_factory with a picklable one, in place."""
    d.default_factory = functools.partial(numpy.zeros, width, dtype=int)
    return d


def _make_indices_picklable(indices: Any) -> Any:
    """Makes the outer factory of the nested defaultdict `indices` picklable."""
    indices.default_factory = functools.partial(defaultdict, int)
    return indices


def _save_checkpoint(path: str, state: dict[str, Any]) -> None:
    """Writes the checkpoint atomically."""
    atomic_io.write_pickle(path, state, tmp_suffix=".tmp")


def _load_checkpoint(path: str | None) -> dict[str, Any] | None:
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def fit_checkpointed(
    infiles: list[io.StringIO],
    devfiles: list[io.StringIO],
    num_symbols: int,
    min_frequency: int = 2,
    verbose: bool = False,
    num_global: int = 0,
    use_moving_window: bool = False,
    window_size: int = 100,
    alpha: float = 2,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 500,
    skip_exhausted_languages: bool = False,
) -> list[str]:
    """Learns num_symbols Parity-aware BPE merges with checkpointing; vendor.pre_tokenizer must be set.

    Args:
        skip_exhausted_languages: skip a language without a pair of at least min_frequency instead of stopping.
    """
    num_train_files = len(infiles)
    num_dev_files = len(devfiles)
    config_key = dict(
        num_symbols=num_symbols, num_train_files=num_train_files, num_dev_files=num_dev_files,
        num_global=num_global, use_moving_window=use_moving_window, min_frequency=min_frequency,
        window_size=window_size if use_moving_window else None, alpha=alpha if use_moving_window else None,
    )
    if skip_exhausted_languages:
        config_key["skip_exhausted_languages"] = True  # only set when true, so checkpoints of the official behaviour still match

    resumed = _load_checkpoint(checkpoint_path)
    if resumed is not None:
        if resumed["config_key"] != config_key:
            raise ValueError(
                f"{checkpoint_path}: checkpoint doesn't match this run "
                f"(saved config {resumed['config_key']!r} != requested {config_key!r}); looks "
                "like it belongs to a different corpus or configuration; delete it if you're "
                "intentionally starting a different experiment."
            )
        array_length = resumed["array_length"]
        dev_width = resumed["dev_width"]
        stats = resumed["stats"]
        big_stats = resumed["big_stats"]
        threshold = resumed["threshold"]
        lengths = resumed["lengths"]
        sorted_vocab = resumed["sorted_vocab"]
        dev_vocab = resumed["dev_vocab"]
        indices = resumed["indices"]
        start_i = resumed["i"]
        merge_lines = list(resumed["merge_lines"])
        selected_indices = deque(resumed["selected_indices"], maxlen=window_size) if use_moving_window else None
        exhausted = set(resumed.get("exhausted", []))
        if verbose:
            print(f"[parity_bpe] resuming from checkpoint at merge {start_i}/{num_symbols}")
    else:
        dev_vocab, sorted_vocab, stats, indices, big_stats, threshold, lengths, array_length = \
            vendor.preprocess_input_data(
                infiles, devfiles, is_dict=False, total_symbols=False,
                num_global=num_global, num_workers=1, bpe_file=None,
            )
        dev_width = len(lengths)
        _make_stats_picklable(stats, array_length)
        _make_stats_picklable(big_stats, array_length)
        _make_stats_picklable(dev_vocab, dev_width)
        _make_indices_picklable(indices)
        start_i = 0
        merge_lines = []
        selected_indices = deque(maxlen=window_size) if use_moving_window else None
        exhausted = set()

    selection_threshold = (alpha * 1.0 / len(threshold)) if use_moving_window else None

    for i in range(start_i, num_symbols):
        if stats:
            if i < num_global:
                max_index = -1
            elif use_moving_window:
                max_index = vendor.select_language_index(lengths, selected_indices, selection_threshold, window_size)
                selected_indices.append(max_index)  # type: ignore[union-attr]
            else:
                max_index = max(range(len(lengths)), key=lambda idx: -1 if idx in exhausted else lengths[idx])
            most_frequent = max(stats, key=lambda x: (stats[x][max_index], x))

        if not stats or (i and stats[most_frequent][max_index] < threshold[max_index]):
            vendor.prune_stats(stats, big_stats, threshold, full_sync=True)
            stats = copy.deepcopy(big_stats)
            most_frequent = max(stats, key=lambda x: (stats[x][max_index], x))
            for l in range(array_length):
                threshold[l] = stats[max(stats, key=lambda x: (stats[x][l], x))][l] * i / (i + 10000.0)
            vendor.prune_stats(stats, big_stats, threshold)

        if stats[most_frequent][max_index] < min_frequency:
            if skip_exhausted_languages and i >= num_global:
                exhausted.add(max_index)
                if verbose:
                    print(f"[parity_bpe] no pair has frequency >= {min_frequency} for language {max_index}; skipping it "
                          f"({len(exhausted)}/{len(lengths)} languages exhausted)")
                if len(exhausted) < len(lengths):
                    continue
            if verbose:
                print(f"[parity_bpe] no pair has frequency >= {min_frequency}; stopping for language {max_index}")
            break

        if verbose:
            print(f"[parity_bpe] pair {i}: {most_frequent[0]} {most_frequent[1]} -> {''.join(most_frequent)}")

        merge_lines.append("{0} {1}".format(*most_frequent))

        changes = vendor.replace_pair(most_frequent, sorted_vocab, indices)
        length_change = vendor.replace_pair_dict(most_frequent, dev_vocab)
        lengths -= length_change

        vendor.update_pair_statistics(most_frequent, changes, stats, indices)

        if not i % 100:
            vendor.prune_stats(stats, big_stats, threshold)

        stats[most_frequent] = numpy.zeros(array_length, dtype=int)

        # Saved after the merge is applied, so a resume never repeats or skips one.
        next_i = i + 1
        if checkpoint_path and checkpoint_every and next_i % checkpoint_every == 0:
            _save_checkpoint(checkpoint_path, {
                "config_key": config_key,
                "array_length": array_length, "dev_width": dev_width,
                "stats": stats, "big_stats": big_stats,
                "threshold": threshold, "lengths": lengths, "sorted_vocab": sorted_vocab,
                "dev_vocab": dev_vocab, "indices": indices,
                "i": next_i, "merge_lines": merge_lines,
                "exhausted": sorted(exhausted),
                "selected_indices": list(selected_indices) if use_moving_window else None,  # type: ignore[arg-type]
            })

    # The fit is done, so the checkpoint is stale.
    if checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    return merge_lines
