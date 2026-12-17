"""Stream a corpus, tokenize it with a systems/ checkpoint and pack the ids into binary shards."""

import argparse
import json
import os
import queue
import sys
import threading
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Iterator
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from common.utils import bytes_utils
from common.utils import atomic_io
from common.utils import config_file
from common.data.sources import corpora
from common.utils import run_info
from common.wandb_utils import tracking
from common.data.dedup import documents as dedup_module
from common.data.spec import loader as spec_loader
from common.data.spec import shards_meta as shards_meta_module
from common.data.spec.checks import validate
from common.data.spec.schema import DataSpec, load_spec
from common.eval import metrics

from systems.pretraining.oov import side as oov_side
from systems.pretraining import shard_dataset
from systems.pretraining import tokenizer_adapter

# bytes only for the synthetic placeholder
_Document = dict[str, str | bytes]

SHARD_SIZE = 100_000_000  # tokens per shard

MAX_DOC_BYTES = 4096  # nonzero because very long documents OOM dense attention

ENCODE_BATCH_SIZE = 32  # documents per encode_batch() call

BUCKET_POOL_MULTIPLIER = 8  # length-bucketing pool, in encode batches


def _dtype_for_vocab(vocab_size: int) -> str:
    return "uint16" if vocab_size <= 65536 else "uint32"


class _ProducerError:
    """Carries an exception from the producer thread to the main thread."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc


_DONE = object()  # the producer finished the stream normally


def _document_source(stream: Iterable[_Document], skip_target: int) -> Iterator[tuple[str, str | bytes, int]]:
    """Yield (lang, text, stream_docs_consumed) per document, not yielding the first skip_target ones."""
    stream_docs_consumed = 0
    for group in stream:
        for lang, text in group.items():
            if stream_docs_consumed < skip_target:
                stream_docs_consumed += 1
                continue
            stream_docs_consumed += 1
            yield lang, text, stream_docs_consumed


def _produce(
    gen_factory: Callable[[], Iterator[Any]], q: "queue.Queue[Any]", stop_event: threading.Event, put_timeout: float = 0.5
) -> None:
    """Push items from gen_factory() onto `q` on a background thread, ending with _DONE or _ProducerError."""

    def put(item: Any) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=put_timeout)
                return True
            except queue.Full:
                continue
        return False

    try:
        for item in gen_factory():
            if not put(item):
                return  # stop_event fired while the queue was full
            if stop_event.is_set():
                return
    except Exception as e:  # noqa: BLE001  relayed to the consumer via _ProducerError
        put(_ProducerError(e))
        return
    put(_DONE)


def _prefetch(gen_factory: Callable[[], Iterator[Any]], queue_size: int) -> Generator[Any, None, None]:
    """Iterate a generator through a background thread, re-raising its errors in the consumer."""
    q: "queue.Queue[Any]" = queue.Queue(maxsize=queue_size)
    stop_event = threading.Event()
    thread = threading.Thread(target=_produce, args=(gen_factory, q, stop_event), daemon=True)
    thread.start()
    try:
        while True:
            item = q.get()
            if item is _DONE:
                return
            if isinstance(item, _ProducerError):
                raise item.exc
            yield item
    finally:
        stop_event.set()
        thread.join()


def _dedup_and_truncate(
    document_source: Iterable[tuple[str, str | bytes, int]], deduper: dedup_module.Deduplicator | None, max_doc_bytes: int
) -> Generator[tuple[Any, ...], None, None]:
    """Deduplicate and truncate documents in stream order, which the MinHash/LSH state relies on."""
    for lang, text, stream_docs_consumed in document_source:
        if not text:
            continue
        raw_bytes = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        if deduper is not None and deduper.is_duplicate(text):  # type: ignore[arg-type]
            yield ("dup", lang, len(raw_bytes), stream_docs_consumed)
            continue
        # Truncate for encoding only; lang_counts["bytes"] counts the full length.
        encode_bytes, was_truncated = bytes_utils.truncate_to_max_bytes(raw_bytes, max_doc_bytes)
        yield ("keep", lang, encode_bytes, len(raw_bytes), was_truncated, stream_docs_consumed)


def prep_dataset(
    dataset_name: str,
    langs: list[str] | str | None = None,
    dataset_config: str | None = None,
    system: str | None = None,
    checkpoint_path: str | None = None,
    output_dir: str | None = None,
    vocab_json_path: str | None = None,
    hash_buckets: int = 0,
    oov_bytes_cap: int = 0,
    max_tokens: int | None = None,
    max_docs: int | None = None,
    tokens_per_language: int | None = None,
    bytes_per_language: int | dict[str, int] | None = None,
    docs_per_language: dict[str, int] | None = None,
    skip_docs_per_language: dict[str, int] | None = None,
    contiguous_langs: bool = False,
    lang_batch_size: int | None = None,
    device: str = "cpu",
    shard_size: int = SHARD_SIZE,
    dedup: bool = True,
    dedup_near_threshold: float = 0.8,
    dedup_num_perm: int = 128,
    dedup_ngram_size: int = 13,
    dedup_min_words_for_near_dup: int = 50,
    max_doc_bytes: int = MAX_DOC_BYTES,
    encode_batch_size: int = ENCODE_BATCH_SIZE,
    bucket_pool_multiplier: int = BUCKET_POOL_MULTIPLIER,
    prep_checkpoint_path: str | None = None,
    prefetch: bool = False,
    prefetch_queue_size: int | None = None,
    prep_context: shards_meta_module.PrepContext | None = None,
) -> shard_dataset.ShardMeta:
    """Stream, dedup, tokenize and pack one dataset into shards, resuming from a prep checkpoint.

    Args:
        dataset_name: one of corpora.ALL_SOURCES.
        langs: language selection, see corpora.stream_groups.
        dataset_config: dataset configuration, see corpora.stream_groups.
        prep_context: origin information for shards_meta v2; defaults to argv and the vocab path.
    """
    started_at = run_info.utc_now()
    os.makedirs(output_dir, exist_ok=True)  # type: ignore[arg-type]
    if oov_bytes_cap:
        # OOV mode: one shared OOV id plus per-shard side files.
        if system not in ("manta", "fanta"):
            raise ValueError(f"oov_bytes_cap needs a span-family system, got {system!r}")
        if hash_buckets not in (0, 1):
            raise ValueError(f"oov_bytes_cap implies hash_buckets=1; got hash_buckets={hash_buckets}")
        hash_buckets = 1
    adapter = tokenizer_adapter.TokenizerAdapter.load(
        system, checkpoint_path, vocab_json_path, device=device, num_hash_buckets=hash_buckets,  # type: ignore[arg-type]
        oov_bytes_cap=oov_bytes_cap,
    )
    if skip_docs_per_language and dedup:
        raise ValueError("skip_docs_per_language counts accepted documents, which only lines up with an earlier prep without dedup")
    dtype_name = _dtype_for_vocab(adapter.vocab_size)
    dtype = np.uint16 if dtype_name == "uint16" else np.uint32

    if prep_checkpoint_path is None:
        prep_checkpoint_path = os.path.join(output_dir, "prep_checkpoint.json")  # type: ignore[arg-type]

    def _bytes_cap(lang: str) -> int | None:
        # One number for all languages, or {lang: bytes} where a missing language gets 0.
        if isinstance(bytes_per_language, dict):
            return bytes_per_language.get(lang, 0)
        return bytes_per_language or None

    def _quota_met(lang: str) -> bool:
        # Counted at acceptance, so kept documents do not depend on the tokenizer.
        if tokens_per_language and lang_counts[lang]["tokens"] >= tokens_per_language:
            return True
        cap = _bytes_cap(lang)
        if cap is not None and (cap > 0 or isinstance(bytes_per_language, dict)) and bytes_accepted[lang] >= cap:
            return True
        # Exact per-language document counts; a missing language gets 0.
        return docs_per_language is not None and docs_accepted[lang] >= docs_per_language.get(lang, 0)

    def _is_lang_done(lang: str) -> bool:
        # Lets stream_groups stop pulling a language whose quota is met.
        return _quota_met(lang)

    lang_batches = None
    if dataset_name in corpora.BITEXT_SOURCES:
        single_stream = corpora.stream_groups(dataset_name, config=dataset_config, is_lang_done=_is_lang_done)
    else:
        langs_for_batching = None
        if lang_batch_size:
            if dataset_name in corpora.PER_LANGUAGE_SOURCES and langs in (None, "all"):
                langs_for_batching = corpora.default_langs(dataset_name)
            elif isinstance(langs, list):
                langs_for_batching = list(langs)
        if langs_for_batching and len(langs_for_batching) > lang_batch_size:  # type: ignore[operator]
            lang_batches = [
                langs_for_batching[i : i + lang_batch_size]  # type: ignore[operator]
                for i in range(0, len(langs_for_batching), lang_batch_size)  # type: ignore[arg-type]
            ]
            single_stream: Iterator[_Document] | None = None  # type: ignore[no-redef]
        else:
            single_stream = corpora.stream_groups(
                dataset_name, langs=langs, config=dataset_config, is_lang_done=_is_lang_done
            )

    if contiguous_langs and lang_batches is None and not (isinstance(langs, list) and len(langs) == 1):
        raise ValueError("contiguous_langs needs lang_batch_size=1 over an explicit --langs list (one language per batch)")
    if contiguous_langs and lang_batches is not None and any(len(b) != 1 for b in lang_batches):
        raise ValueError("contiguous_langs needs lang_batch_size=1 so each batch is one language")

    resume = os.path.exists(prep_checkpoint_path)
    if resume:
        with open(prep_checkpoint_path) as f:
            _ckpt = json.load(f)
        # batch_idx is only valid for the lang_batch_size that produced it.
        ckpt_lang_batch_size = _ckpt.get("lang_batch_size")
        if lang_batches is not None and ckpt_lang_batch_size != lang_batch_size:
            raise ValueError(
                f"{prep_checkpoint_path} was written with lang_batch_size="
                f"{ckpt_lang_batch_size!r}, but this run passed lang_batch_size="
                f"{lang_batch_size!r}; resuming would silently point batch_idx at a "
                "different set of languages. Either pass the original lang_batch_size, "
                "or delete this checkpoint (and its .buffer.bin sibling) to start fresh "
                "with the new value."
            )
        # A different hash_buckets would mix two id spaces on disk.
        ckpt_hash_buckets = _ckpt.get("hash_buckets", 0)
        if ckpt_hash_buckets != hash_buckets:
            raise ValueError(
                f"{prep_checkpoint_path} was written with hash_buckets="
                f"{ckpt_hash_buckets!r}, but this run passed hash_buckets="
                f"{hash_buckets!r}; resuming would silently mix two different id "
                "spaces across this shard_dir's own shard files. Either pass the "
                "original hash_buckets, or delete this checkpoint (and its .buffer.bin "
                "sibling) to start fresh with the new value."
            )
        ckpt_bytes_quota = _ckpt.get("bytes_per_language")
        if ckpt_bytes_quota != bytes_per_language:
            raise ValueError(
                f"{prep_checkpoint_path} was written with bytes_per_language={ckpt_bytes_quota!r}, but this "
                f"run passed bytes_per_language={bytes_per_language!r}; the accepted-document set would "
                "silently differ across the resume point. Pass the original value, or delete this checkpoint."
            )
        if _ckpt.get("docs_per_language") != docs_per_language:
            raise ValueError(
                f"{prep_checkpoint_path} was written with a different docs_per_language; the accepted-"
                "document set would silently differ across the resume point. Pass the original "
                "--match-docs-from, or delete this checkpoint."
            )
        if _ckpt.get("skip_docs_per_language") != skip_docs_per_language or _ckpt.get("contiguous_langs", False) != contiguous_langs:
            raise ValueError(
                f"{prep_checkpoint_path} was written with different skip_docs_per_language / contiguous_langs; "
                "the held-out document set would silently differ across the resume point. Pass the original "
                "--heldout-from, or delete this checkpoint."
            )
        ckpt_oov_cap = _ckpt.get("oov_bytes_cap", 0)
        if ckpt_oov_cap != oov_bytes_cap:
            raise ValueError(
                f"{prep_checkpoint_path} was written with oov_bytes_cap={ckpt_oov_cap!r}, but this "
                f"run passed oov_bytes_cap={oov_bytes_cap!r}; the side files would not line up. "
                "Pass the original value, or delete this checkpoint (and its buffer siblings)."
            )
        print(f"\nresuming from {prep_checkpoint_path}: {_ckpt['total_tokens']:,} tokens / "
              f"{_ckpt['num_docs']:,} docs / {len(_ckpt['shard_files'])} shards already written")
    else:
        _ckpt = None

    shard_files = list(_ckpt["shard_files"]) if resume else []
    buffer = np.empty(shard_size, dtype=dtype)
    buffer_pos = 0
    if resume and _ckpt["buffer_pos"] > 0:
        # Restore tokens not yet written to a shard at checkpoint time.
        buffer_pos = _ckpt["buffer_pos"]
        buffer[:buffer_pos] = np.fromfile(
            prep_checkpoint_path + ".buffer.bin", dtype=dtype, count=buffer_pos
        )
    # One length byte and the span bytes per OOV id in `buffer`, in order.
    oov_len_buf = bytearray()
    oov_byte_buf = bytearray()
    oov_len_ckpt_path = prep_checkpoint_path + ".oovlen.buffer.bin"
    oov_byte_ckpt_path = prep_checkpoint_path + ".oovbytes.buffer.bin"
    if resume and oov_bytes_cap and _ckpt["buffer_pos"] > 0:
        with open(oov_len_ckpt_path, "rb") as f:
            oov_len_buf.extend(f.read())
        with open(oov_byte_ckpt_path, "rb") as f:
            oov_byte_buf.extend(f.read())
    total_tokens = _ckpt["total_tokens"] if resume else 0
    num_docs = _ckpt["num_docs"] if resume else 0
    shard_idx = _ckpt["shard_idx"] if resume else 0
    start_batch_idx = _ckpt.get("batch_idx", 0) if resume else 0
    batch_idx = start_batch_idx
    # Used to fast-forward past a prior run's progress; reset per batch.
    stream_docs_consumed = 0
    skip_target = _ckpt["stream_docs_consumed"] if resume else 0
    # {lang: {docs, tokens, bytes}}
    lang_counts = defaultdict(
        lambda: {"docs": 0, "tokens": 0, "bytes": 0}, _ckpt["lang_counts"] if resume else {}
    )
    # Raw bytes accepted per language after truncation, for bytes_per_language.
    bytes_accepted = defaultdict(int, (_ckpt.get("bytes_accepted") or {}) if resume else {})
    docs_accepted = defaultdict(int, (_ckpt.get("docs_accepted") or {}) if resume else {})
    # Documents skipped per language, for skip_docs_per_language.
    docs_skipped = defaultdict(int, (_ckpt.get("docs_skipped") or {}) if resume else {})
    # {lang: [first_token, end_token)} in the flat shard stream.
    lang_token_ranges = dict((_ckpt.get("lang_token_ranges") or {}) if resume else {})
    batch_start_tokens = _ckpt.get("batch_start_tokens", 0) if resume else 0
    # Deliberately not restored from the checkpoint.
    deduper = (
        dedup_module.Deduplicator(
            near_dup_threshold=dedup_near_threshold,
            num_perm=dedup_num_perm,
            ngram_size=dedup_ngram_size,
            min_words_for_near_dup=dedup_min_words_for_near_dup,
        )
        if dedup
        else None
    )
    dropped_dup_docs = _ckpt["dropped_duplicate_docs"] if resume else 0
    dropped_dup_bytes = _ckpt["dropped_duplicate_bytes"] if resume else 0
    dropped_dup_by_lang = defaultdict(
        lambda: {"docs": 0, "bytes": 0}, _ckpt["dropped_duplicates_by_lang"] if resume else {}
    )
    dropped_quota_docs = _ckpt.get("dropped_quota_docs", 0) if resume else 0
    dropped_quota_by_lang = defaultdict(
        int, (_ckpt.get("dropped_quota_by_lang") or {}) if resume else {}
    )
    num_truncated_docs = _ckpt["num_truncated_docs"] if resume else 0
    num_truncated_by_lang = defaultdict(
        int, _ckpt["num_truncated_by_lang"] if resume else {}
    )

    def flush() -> None:
        nonlocal buffer_pos, shard_idx
        if buffer_pos == 0:
            return
        name = f"shard_{shard_idx:05d}.bin"
        buffer[:buffer_pos].tofile(os.path.join(output_dir, name))  # type: ignore[arg-type]
        if oov_bytes_cap:
            # Later OOV entries (from a document straddling the boundary) stay queued for the next shard.
            n_oov = int((buffer[:buffer_pos] == adapter._hash_base).sum())
            lens = np.frombuffer(bytes(oov_len_buf[:n_oov]), dtype=np.uint8)
            n_bytes = int(lens.sum(dtype=np.int64))
            oov_side.write_side_files(
                output_dir, name, buffer[:buffer_pos], lens, bytes(oov_byte_buf[:n_bytes]), adapter._hash_base  # type: ignore[arg-type]
            )
            del oov_len_buf[:n_oov]
            del oov_byte_buf[:n_bytes]
        shard_files.append(name)
        shard_idx += 1
        buffer_pos = 0

    buffer_checkpoint_path = prep_checkpoint_path + ".buffer.bin"

    def write_prep_checkpoint() -> None:
        # Only after a whole pool, since bucketing reorders documents within it.
        ckpt = {
            "batch_idx": batch_idx,
            "lang_batch_size": lang_batch_size,
            "hash_buckets": hash_buckets,
            "oov_bytes_cap": oov_bytes_cap,
            "bytes_per_language": bytes_per_language,
            "bytes_accepted": dict(bytes_accepted),
            "docs_per_language": docs_per_language,
            "docs_accepted": dict(docs_accepted),
            "skip_docs_per_language": skip_docs_per_language,
            "docs_skipped": dict(docs_skipped),
            "contiguous_langs": contiguous_langs,
            "lang_token_ranges": lang_token_ranges,
            "batch_start_tokens": batch_start_tokens,
            "stream_docs_consumed": stream_docs_consumed,
            "total_tokens": total_tokens,
            "num_docs": num_docs,
            "shard_idx": shard_idx,
            "shard_files": shard_files,
            "buffer_pos": buffer_pos,
            "lang_counts": dict(lang_counts),
            "dropped_duplicate_docs": dropped_dup_docs,
            "dropped_duplicate_bytes": dropped_dup_bytes,
            "dropped_duplicates_by_lang": dict(dropped_dup_by_lang),
            "dropped_quota_docs": dropped_quota_docs,
            "dropped_quota_by_lang": dict(dropped_quota_by_lang),
            "num_truncated_docs": num_truncated_docs,
            "num_truncated_by_lang": dict(num_truncated_by_lang),
        }
        with atomic_io.atomic_path(buffer_checkpoint_path, ".tmp") as buffer_tmp_path:
            buffer[:buffer_pos].tofile(buffer_tmp_path)
        if oov_bytes_cap:
            for path, buf in ((oov_len_ckpt_path, oov_len_buf), (oov_byte_ckpt_path, oov_byte_buf)):
                with atomic_io.atomic_path(path, ".tmp") as tmp_path, open(tmp_path, "wb") as f:
                    f.write(buf)
        atomic_io.write_json(prep_checkpoint_path, ckpt, tmp_suffix=".tmp")  # Written after the buffer file, so a crash cannot leave it referencing missing data.

    # (lang, encode_bytes, raw_byte_len) tuples awaiting a batched encode() call.
    pending: list[tuple[str, str | bytes, int]] = []
    pool_size = encode_batch_size * max(bucket_pool_multiplier, 1)

    def process_pending(final: bool = False) -> None:
        nonlocal buffer_pos, shard_idx, total_tokens, num_docs
        if not pending:
            return
        if not final and len(pending) < pool_size:
            return
        # Sort by length so each encode batch holds similarly sized documents.
        pending.sort(key=lambda p: len(p[1]))
        flushed_this_call = False
        for start in range(0, len(pending), encode_batch_size):
            chunk = pending[start : start + encode_batch_size]
            langs_batch = [p[0] for p in chunk]
            bytes_batch = [p[1] for p in chunk]
            if oov_bytes_cap:
                encoded = adapter.encode_batch_with_oov(bytes_batch, langs_batch)  # type: ignore[arg-type]
            else:
                encoded = [(ids, []) for ids in adapter.encode_batch(bytes_batch, langs_batch)]  # type: ignore[arg-type]
            for (lang, _, raw_len), (ids, oov_spans) in zip(chunk, encoded):
                ids = list(ids)
                ids.append(adapter.eos_id)
                if oov_spans:
                    oov_len_buf.extend(len(b) for b in oov_spans)
                    oov_byte_buf.extend(b"".join(oov_spans))
                num_docs += 1
                lang_counts[lang]["docs"] += 1
                lang_counts[lang]["tokens"] += len(ids)
                lang_counts[lang]["bytes"] += raw_len

                i = 0
                while i < len(ids):
                    n = min(len(ids) - i, shard_size - buffer_pos)
                    buffer[buffer_pos : buffer_pos + n] = ids[i : i + n]
                    buffer_pos += n
                    i += n
                    total_tokens += n
                    pbar.update(n)
                    if buffer_pos == shard_size:
                        flush()
                        flushed_this_call = True
        pending.clear()
        if flushed_this_call and not final:
            write_prep_checkpoint()

    pbar = tqdm(
        desc=f"tokenizing {dataset_name}", unit="tok", unit_scale=True,
        initial=total_tokens if resume else 0,
    )

    num_batches = len(lang_batches) if lang_batches is not None else 1
    stop_all = False
    while batch_idx < num_batches:
        if lang_batches is not None:
            stream = corpora.stream_groups(
                dataset_name, langs=lang_batches[batch_idx], config=dataset_config, is_lang_done=_is_lang_done
            )
            current_batch_langs = set(lang_batches[batch_idx])
        else:
            stream = single_stream
            current_batch_langs = None
        # Only the interrupted batch can have a nonzero skip_target.
        skip_target = _ckpt["stream_docs_consumed"] if (resume and batch_idx == start_batch_idx) else 0
        stream_docs_consumed = 0
        if not (resume and batch_idx == start_batch_idx):
            batch_start_tokens = total_tokens  # The pool was written out at the last batch end.

        def build_records() -> Generator[tuple[Any, ...], None, None]:
            return _dedup_and_truncate(_document_source(stream, skip_target), deduper, max_doc_bytes)  # type: ignore[arg-type]

        if prefetch:
            resolved_queue_size = prefetch_queue_size if prefetch_queue_size else 2 * pool_size
            record_source = _prefetch(build_records, resolved_queue_size)
        else:
            record_source = build_records()

        try:
            for record in record_source:
                if record[0] == "dup":
                    # Dropped before tokenization but still counted, so the drop rate stays visible.
                    _, lang, raw_len, stream_docs_consumed = record
                    dropped_dup_docs += 1
                    dropped_dup_bytes += raw_len
                    dropped_dup_by_lang[lang]["docs"] += 1
                    dropped_dup_by_lang[lang]["bytes"] += raw_len
                    continue
                _, lang, encode_bytes, raw_len, was_truncated, stream_docs_consumed = record
                if skip_docs_per_language and docs_skipped[lang] < skip_docs_per_language.get(lang, 0):
                    docs_skipped[lang] += 1  # used by an earlier prep (held-out mode)
                    continue
                if _quota_met(lang):
                    # Over quota: drop before tokenization so other languages keep flowing.
                    dropped_quota_docs += 1
                    dropped_quota_by_lang[lang] += 1
                    continue
                if was_truncated:
                    num_truncated_docs += 1
                    num_truncated_by_lang[lang] += 1
                bytes_accepted[lang] += len(encode_bytes)
                docs_accepted[lang] += 1
                pending.append((lang, encode_bytes, raw_len))
                process_pending()

                if (max_tokens and total_tokens >= max_tokens) or (max_docs and num_docs >= max_docs):
                    stop_all = True
                    break
                if (
                    current_batch_langs is not None
                    and (tokens_per_language or bytes_per_language or docs_per_language is not None)
                    and all(_quota_met(l) for l in current_batch_langs)
                ):
                    # All quotas met; do not wait for streams that may never end.
                    break
        finally:
            # With prefetch, this stops and joins the producer thread.
            record_source.close()

        if contiguous_langs:
            # Drain the pool so this language's tokens end exactly here.
            process_pending(final=True)
            batch_lang = lang_batches[batch_idx][0] if lang_batches is not None else langs[0]  # type: ignore[index]
            lang_token_ranges[batch_lang] = [batch_start_tokens, total_tokens]
        batch_idx += 1
        if stop_all:
            break

    process_pending(final=True)
    flush()
    pbar.close()

    assert not oov_len_buf and not oov_byte_buf, (
        "OOV side buffers not fully consumed after the final write out; ids and side data are out of step"
    )
    assert sum(c["tokens"] for c in lang_counts.values()) == total_tokens, (
        "lang_counts token sum diverged from total_tokens; a real bug in the "
        "accounting above, not just a cosmetic mismatch"
    )

    # 0 means equal token shares; near 1 means a few languages dominate.
    lang_token_gini = metrics.gini_coefficient([c["tokens"] for c in lang_counts.values()])

    if dedup:
        docs_seen = num_docs + dropped_dup_docs
        drop_rate = dropped_dup_docs / docs_seen if docs_seen else 0.0
        print(
            f"\ndedup: dropped {dropped_dup_docs:,} of {docs_seen:,} documents seen "
            f"({drop_rate:.1%}, {dropped_dup_bytes:,} bytes) as exact/near duplicates"
        )
        for lang, counts in sorted(dropped_dup_by_lang.items(), key=lambda kv: -kv[1]["docs"]):
            print(f"    {lang:12s} dropped_docs={counts['docs']:8,d}  dropped_bytes={counts['bytes']:12,d}")

    if tokens_per_language:
        print(
            f"\ntokens_per_language={tokens_per_language:,}: dropped {dropped_quota_docs:,} "
            "documents from languages that had already reached quota"
        )
        for lang, count in sorted(dropped_quota_by_lang.items(), key=lambda kv: -kv[1]):
            print(f"    {lang:12s} dropped_docs={count:,}")
        under_quota = [
            lang for lang in lang_counts if lang_counts[lang]["tokens"] < tokens_per_language
        ]
        if under_quota:
            print(
                f"    {len(under_quota)} language(s) never reached quota (ran out of raw "
                f"text first): {sorted(under_quota)}"
            )

    if bytes_per_language:
        quota_desc = (f"per-language caps for {len(bytes_per_language)} languages"
                      if isinstance(bytes_per_language, dict) else f"{bytes_per_language:,}")
        print(
            f"\nbytes_per_language={quota_desc}: dropped {dropped_quota_docs:,} "
            "documents from languages that had already reached quota"
        )
        for lang, count in sorted(dropped_quota_by_lang.items(), key=lambda kv: -kv[1]):
            print(f"    {lang:12s} dropped_docs={count:,}")
        under_bytes = [lang for lang in lang_counts if bytes_accepted[lang] < (_bytes_cap(lang) or 0)]
        if under_bytes:
            print(
                f"    {len(under_bytes)} language(s) never reached the byte quota (ran out of raw "
                f"text first): {sorted(under_bytes)}"
            )

    if max_doc_bytes:
        trunc_rate = num_truncated_docs / num_docs if num_docs else 0.0
        print(
            f"\nmax_doc_bytes={max_doc_bytes}: truncated {num_truncated_docs:,}/{num_docs:,} "
            f"kept documents ({trunc_rate:.2%}) before encoding"
        )
        for lang, count in sorted(num_truncated_by_lang.items(), key=lambda kv: -kv[1]):
            print(f"    {lang:12s} truncated_docs={count:,}")

    print(f"\n{len(lang_counts)} language(s) encountered (token-share gini={lang_token_gini:.4f}):")
    for lang, counts in sorted(lang_counts.items(), key=lambda kv: -kv[1]["tokens"]):
        frac = counts["tokens"] / total_tokens if total_tokens else 0.0
        # "tokens" includes eos_id, so the rate is very slightly low.
        rate = metrics.compression_rate(counts["bytes"], counts["tokens"])
        print(
            f"  {lang:12s} docs={counts['docs']:8,d}  tokens={counts['tokens']:12,d}  "
            f"bytes={counts['bytes']:12,d}  compression_rate={rate:6.3f}  ({frac:5.1%})"
        )

    meta = {
        "dataset": dataset_name,
        "langs": langs,
        "dataset_config": dataset_config,
        "system": system,
        "checkpoint": checkpoint_path,
        "vocab_size": adapter.vocab_size,
        "eos_id": adapter.eos_id,
        "hash_buckets": hash_buckets,  # later consumers must use the same id space
        "oov_bytes_cap": oov_bytes_cap,
        "oov_id": adapter._hash_base if oov_bytes_cap else None,
        "oov_block": oov_side.BLOCK if oov_bytes_cap else None,
        "dtype": dtype_name,
        "total_tokens": total_tokens,
        "num_docs": num_docs,
        "shard_files": shard_files,
        "lang_counts": dict(lang_counts),  # realized counts, unlike the requested "langs"
        "lang_token_gini": lang_token_gini,
        "dedup_enabled": dedup,
        "dropped_duplicate_docs": dropped_dup_docs,
        "dropped_duplicate_bytes": dropped_dup_bytes,
        "dropped_duplicates_by_lang": dict(dropped_dup_by_lang),
        "tokens_per_language": tokens_per_language,
        "bytes_per_language": bytes_per_language,
        "bytes_accepted_by_lang": dict(bytes_accepted),
        "docs_per_language": docs_per_language,
        "skip_docs_per_language": skip_docs_per_language,
        "lang_token_ranges": lang_token_ranges if contiguous_langs else None,
        "dropped_quota_docs": dropped_quota_docs,
        "dropped_quota_by_lang": dict(dropped_quota_by_lang),
        "max_doc_bytes": max_doc_bytes,
        "num_truncated_docs": num_truncated_docs,
        "num_truncated_by_lang": dict(num_truncated_by_lang),
    }
    ctx = prep_context or shards_meta_module.PrepContext(argv=sys.argv, vocab_json_path=vocab_json_path)
    ctx.started_at = ctx.started_at or started_at
    ctx.vocab_json_path = ctx.vocab_json_path or vocab_json_path
    meta = shards_meta_module.write_shards_meta(output_dir, meta, ctx)  # type: ignore[arg-type]
    if os.path.exists(prep_checkpoint_path):
        # Remove the checkpoint so an identical later run does not fast-forward.
        os.remove(prep_checkpoint_path)
    for leftover in (buffer_checkpoint_path, oov_len_ckpt_path, oov_byte_ckpt_path):
        if os.path.exists(leftover):
            os.remove(leftover)
    print(
        f"\nwrote {total_tokens:,} tokens ({num_docs:,} documents) across "
        f"{len(shard_files)} shards to {output_dir}"
    )
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tokenize a corpus (common.data.sources.corpora registry) into packed token shards."
    )
    parser.add_argument("--dataset", choices=corpora.ALL_SOURCES, required=True)
    parser.add_argument("--langs", type=str, default=None, help="comma-separated language codes (not used for bitext sources)")
    parser.add_argument("--dataset-config", type=str, default=None, help="pair name or 'all' for the bitext sources (opus100, smol)")
    parser.add_argument("--system", choices=tokenizer_adapter.ALL_SYSTEMS, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--vocab-json", type=str, default=None, help="required for the span-family systems (manta/fanta)")
    parser.add_argument("--hash-buckets", type=int, default=0, help="extra ids that hash out-of-vocabulary spans (0 splits them into bytes)")
    parser.add_argument(
        "--oov-bytes-cap", type=int, default=0,
        help="map out-of-vocabulary spans to one shared id and write their bytes, at most this many per token, to side files",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument(
        "--heldout-from", type=str, default=None, metavar="SHARDS_META_JSON",
        help="build a held-out set from the documents that this earlier prep did not use",
    )
    parser.add_argument("--heldout-docs", type=int, default=500, help="documents per language with --heldout-from")
    parser.add_argument(
        "--skip-docs-from", type=str, default=None, metavar="SKIP_JSON",
        help="JSON with per-language document counts to skip before filling the quotas",
    )
    parser.add_argument("--bytes-per-language-json", type=str, default=None, help="JSON {language: bytes} with per-language byte caps")
    parser.add_argument("--bytes-per-language", type=int, default=None, help="cap on accepted UTF-8 bytes per language")
    parser.add_argument(
        "--match-docs-from", type=str, default=None, metavar="SHARDS_META_JSON",
        help="keep exactly the per-language document counts of this earlier prep",
    )
    parser.add_argument("--lang-batch-size", type=int, default=None, help="process languages in sequential groups of this size")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    parser.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True, help="drop exact and near-duplicate documents")
    parser.add_argument("--max-doc-bytes", type=int, default=MAX_DOC_BYTES, help="truncate documents to this many UTF-8 bytes (0 disables)")
    parser.add_argument(
        "--spec", type=str, default=None, metavar="SPEC_YML",
        help="data spec that sets skip counts and held-out ranges for --role",
    )
    parser.add_argument("--role", type=str, default=None, choices=["pretrain", "heldout"], help="the spec role to prep (with --spec)")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="pretraining")
    parser.add_argument("--run-name", type=str, default="")
    # Fixed settings without a flag, kept because shards_meta.json and W&B record them.
    parser.set_defaults(
        tokens_per_language=None, dedup_near_threshold=0.8, dedup_num_perm=128, dedup_ngram_size=13,
        dedup_min_words_for_near_dup=50, encode_batch_size=ENCODE_BATCH_SIZE, bucket_pool_multiplier=BUCKET_POOL_MULTIPLIER,
        prep_checkpoint_path=None, prefetch=False, prefetch_queue_size=None,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    if args.dataset in corpora.BITEXT_SOURCES and args.langs:
        print(
            f"warning: --langs is ignored for --dataset {args.dataset} "
            "(selected via --dataset-config instead)"
        )
    langs = None
    if args.langs is not None:
        langs = "all" if args.langs == "all" else args.langs.split(",")

    bytes_per_language: int | dict[str, int] | None = args.bytes_per_language
    if args.bytes_per_language_json:
        if args.bytes_per_language:
            raise SystemExit("--bytes-per-language-json and --bytes-per-language are mutually exclusive")
        with open(args.bytes_per_language_json) as f:
            bytes_per_language = {lang: int(n) for lang, n in json.load(f).items()}

    docs_per_language = None
    if args.match_docs_from:
        with open(args.match_docs_from) as f:
            docs_per_language = {lang: c["docs"] for lang, c in json.load(f)["lang_counts"].items()}
        print(f"--match-docs-from {args.match_docs_from}: {sum(docs_per_language.values()):,} documents across "
              f"{len(docs_per_language)} languages")

    skip_docs = None
    lang_batch_size = args.lang_batch_size
    spec: DataSpec | None = None
    heldout_mode = bool(args.heldout_from)
    if bool(args.spec) != bool(args.role):
        raise SystemExit("--spec and --role go together")
    if args.spec:
        if args.heldout_from or args.match_docs_from or (args.skip_docs_from and args.role == "heldout"):
            raise SystemExit("--spec/--role sets the skip counts itself; drop --heldout-from/--match-docs-from (and --skip-docs-from "
                             "for held-out); for a pretrain top-up --skip-docs-from adds ABSOLUTE start positions on top of the spec's")
        if args.dedup:
            raise SystemExit("--spec/--role skips documents by stream position, which only lines up without dedup: add --no-dedup")
        spec = load_spec(args.spec)
        validate(spec).raise_if_errors()
        plan = resolve_spec_prep(spec, args.role, args.dataset, langs if isinstance(langs, list) else None)
        skip_docs, langs, heldout_mode = plan["skip"], plan["langs"], plan["heldout"]
        if args.skip_docs_from:  # A top-up starts at the later of the spec start and where the earlier prep stopped.
            with open(args.skip_docs_from) as f:
                after = {lang: c["docs"] for lang, c in json.load(f)["lang_counts"].items()}
            skip_docs = {lang: max(n, after.get(lang, 0)) for lang, n in skip_docs.items()}
        if heldout_mode:
            if bytes_per_language or args.tokens_per_language:
                raise SystemExit("--role heldout sets its own per-language document counts; drop the other quota flags")
            docs_per_language, lang_batch_size = plan["docs"], 1
        print(f"--spec {args.spec} --role {args.role}: {args.dataset} starts at positions "
              f"{sorted(set(skip_docs.values()))} over {len(langs)} languages" + (" (held-out set)" if heldout_mode else ""))
    if args.heldout_from:
        if args.match_docs_from or args.bytes_per_language or args.tokens_per_language:
            raise SystemExit("--heldout-from sets its own per-language document counts; drop the other quota flags")
        with open(args.heldout_from) as f:
            used = {lang: c["docs"] for lang, c in json.load(f)["lang_counts"].items()}
        skip_docs = used
        docs_per_language = {lang: args.heldout_docs for lang in used}
        if langs is None:
            langs = list(used)
        lang_batch_size = 1
        print(f"--heldout-from {args.heldout_from}: skipping {sum(used.values()):,} used documents, then taking "
              f"{args.heldout_docs} per language over {len(used)} languages")

    if args.skip_docs_from and not args.spec:
        if args.heldout_from:
            raise SystemExit("--skip-docs-from and --heldout-from both set the skip counts; use one")
        with open(args.skip_docs_from) as f:
            skip_docs = {lang: c["docs"] for lang, c in json.load(f)["lang_counts"].items()}
        print(f"--skip-docs-from {args.skip_docs_from}: skipping {sum(skip_docs.values()):,} used documents over "
              f"{len(skip_docs)} languages")

    run = tracking.init_run(
        "data_prep", _wandb_config(args, langs, lang_batch_size), key=args.run_name or (spec.name if spec else args.dataset),
        spec=spec, spec_role=args.role, project=args.wandb_project, name=args.run_name or None, use_wandb=args.use_wandb)
    ctx = shards_meta_module.PrepContext(
        argv=sys.argv, args=vars(args), spec=spec, spec_role=args.role, vocab_json_path=args.vocab_json,
        seed=spec.role(args.role).seed if spec else None, wandb=run.wandb_info(), started_at=run_info.utc_now(),
        extra={"heldout_mode": heldout_mode, "skip_docs_total": sum(skip_docs.values()) if skip_docs else 0})
    try:
        meta = prep_dataset(
            dataset_name=args.dataset,
            langs=langs,
            dataset_config=args.dataset_config,
            system=args.system,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            vocab_json_path=args.vocab_json,
            hash_buckets=args.hash_buckets,
            oov_bytes_cap=args.oov_bytes_cap,
            max_tokens=args.max_tokens,
            max_docs=args.max_docs,
            tokens_per_language=args.tokens_per_language,
            bytes_per_language=bytes_per_language,
            docs_per_language=docs_per_language,
            skip_docs_per_language=skip_docs,
            contiguous_langs=heldout_mode,
            lang_batch_size=lang_batch_size,
            device=args.device,
            shard_size=args.shard_size,
            dedup=args.dedup,
            dedup_near_threshold=args.dedup_near_threshold,
            dedup_num_perm=args.dedup_num_perm,
            dedup_ngram_size=args.dedup_ngram_size,
            dedup_min_words_for_near_dup=args.dedup_min_words_for_near_dup,
            max_doc_bytes=args.max_doc_bytes,
            encode_batch_size=args.encode_batch_size,
            bucket_pool_multiplier=args.bucket_pool_multiplier,
            prep_checkpoint_path=args.prep_checkpoint_path,
            prefetch=args.prefetch,
            prefetch_queue_size=args.prefetch_queue_size,
            prep_context=ctx,
        )
        _log_prep(run, meta, args)
    finally:
        run.finish()


def resolve_spec_prep(spec: DataSpec, role: str, dataset: str, langs: list[str] | None = None) -> dict[str, Any]:
    """Resolve --spec/--role for one dataset into skip positions, languages, the heldout flag and doc counts."""
    ranges = {lang: r for per in spec_loader.role_ranges(spec, role, dataset).values() for lang, r in per.items()}
    if not ranges:
        raise SystemExit(f"spec {spec.name!r} role {role!r} has no stream part for --dataset {dataset!r}")
    if langs is not None:
        missing = [lang for lang in langs if lang not in ranges]
        if missing:
            raise SystemExit(f"--langs {missing} are not languages of {role!r}/{dataset} in the spec (canonical keys expected)")
        ranges = {lang: ranges[lang] for lang in langs}
    out: dict[str, Any] = {"skip": {lang: r.start for lang, r in ranges.items()}, "langs": list(ranges), "heldout": role == "heldout"}
    if role == "heldout":
        out["docs"] = {lang: r.length() for lang, r in ranges.items()}
    elif any(r.stop is not None for r in ranges.values()):
        raise SystemExit(f"role {role!r} has bounded ranges; data_prep --spec only preps open-ended 'pretrain' and 'heldout'")
    return out


def _wandb_config(args: argparse.Namespace, langs: Any, lang_batch_size: int | None) -> dict[str, Any]:
    keys = ("dataset", "dataset_config", "system", "checkpoint", "hash_buckets", "oov_bytes_cap", "output_dir", "max_tokens",
            "max_docs", "tokens_per_language", "bytes_per_language", "match_docs_from", "heldout_from", "skip_docs_from", "dedup",
            "dedup_near_threshold", "dedup_num_perm", "dedup_ngram_size", "dedup_min_words_for_near_dup", "max_doc_bytes",
            "encode_batch_size", "bucket_pool_multiplier", "prefetch", "prefetch_queue_size", "vocab_json", "spec", "role")
    return {**{k: getattr(args, k) for k in keys}, "langs": langs, "lang_batch_size": lang_batch_size}


def _log_prep(run: tracking.Run, meta: dict[str, Any], args: argparse.Namespace) -> None:
    """Log the corpus makeup and the tokenizer, vocab and shard identities to W&B, if enabled."""
    tracking.log_artifact_refs(run, tokenizer_checkpoint=args.checkpoint, vocab_json=args.vocab_json, shards_dir=args.output_dir)
    if not run.enabled:
        return
    import wandb

    total = meta["total_tokens"]
    lang_rows = [[lang, c["docs"], c["tokens"], c["tokens"] / total if total else 0.0, c["bytes"],
                  metrics.compression_rate(c["bytes"], c["tokens"])]
                 for lang, c in sorted(meta["lang_counts"].items(), key=lambda kv: -kv[1]["tokens"])]
    dedup_rows = [[lang, c["docs"], c["bytes"]] for lang, c in sorted(meta["dropped_duplicates_by_lang"].items(), key=lambda kv: -kv[1]["docs"])]
    docs_seen = meta["num_docs"] + meta["dropped_duplicate_docs"]
    stats = {
        "total_tokens": total, "num_docs": meta["num_docs"], "num_languages": len(meta["lang_counts"]),
        "lang_token_gini": meta["lang_token_gini"],
        "lang_counts": wandb.Table(columns=["lang", "docs", "tokens", "token_fraction", "bytes", "compression_rate"], data=lang_rows),
        "dropped_duplicate_docs": meta["dropped_duplicate_docs"], "dropped_duplicate_bytes": meta["dropped_duplicate_bytes"],
        "dropped_duplicate_rate": meta["dropped_duplicate_docs"] / docs_seen if docs_seen else 0.0,
        "dropped_duplicates_by_lang": wandb.Table(columns=["lang", "dropped_docs", "dropped_bytes"], data=dedup_rows),
        "num_truncated_docs": meta["num_truncated_docs"],
        "truncated_rate": meta["num_truncated_docs"] / meta["num_docs"] if meta["num_docs"] else 0.0,
    }
    for source, c in (meta.get("per_source") or {}).items():
        stats.update({f"per_source/{source}/{k}": v for k, v in c.items()})
    per_lang = meta.get("per_language") or {}
    stats["per_language"] = wandb.Table(
        columns=["lang", "docs", "tokens", "bytes", "bytes_accepted", "truncated_docs", "dropped_quota_docs", "range_start", "range_end"],
        data=[[lang, c["docs"], c["tokens"], c["bytes"], c["bytes_accepted"], c["truncated_docs"], c["dropped_quota_docs"],
               c["ranges"][0]["start"], c["ranges"][0]["end"]] for lang, c in sorted(per_lang.items())])
    run.log(stats)
    run.set_final({k: v for k, v in stats.items() if isinstance(v, (int, float)) and "/" not in k})
    print(f"logged corpus language makeup to wandb project={run.project!r}")


if __name__ == "__main__":
    main()
