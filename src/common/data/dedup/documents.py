"""Corpus-level exact and near-duplicate document deduplication applied before sharding."""

import array
import hashlib
import math
from collections.abc import Iterator

from datasketch import MinHash, MinHashLSH

from common.data.dedup import ngrams


class BloomFilter:
    """Fixed-memory set membership with possible false positives but no false negatives."""

    def __init__(self, capacity: int, error_rate: float = 0.01) -> None:
        self.capacity = capacity
        self.error_rate = error_rate
        self.num_bits = max(8, int(-capacity * math.log(error_rate) / (math.log(2) ** 2)))
        self.num_hashes = max(1, round((self.num_bits / capacity) * math.log(2)))
        self._words = array.array("Q", [0]) * ((self.num_bits + 63) // 64)

    def _positions(self, h1: int, h2: int) -> Iterator[int]:
        for i in range(self.num_hashes):
            yield (h1 + i * h2) % self.num_bits

    def add(self, h1: int, h2: int) -> None:
        for pos in self._positions(h1, h2):
            self._words[pos // 64] |= 1 << (pos % 64)

    def might_contain(self, h1: int, h2: int) -> bool:
        return all(self._words[pos // 64] & (1 << (pos % 64)) for pos in self._positions(h1, h2))


def _exact_key(text: str) -> bytes:
    return hashlib.blake2b(" ".join(ngrams.normalize_words(text)).encode("utf-8"), digest_size=16).digest()


def _exact_hash_pair(text: str) -> tuple[int, int]:
    """Return two 64-bit hashes of the exact key for Bloom filter double hashing."""
    digest = _exact_key(text)
    return int.from_bytes(digest[:8], "little"), int.from_bytes(digest[8:], "little")


class Deduplicator:
    """Per-run deduplicator in which the first document of a duplicate cluster wins."""

    def __init__(
        self,
        near_dup_threshold: float = 0.8,
        num_perm: int = 128,
        ngram_size: int = 13,
        min_words_for_near_dup: int = 50,
        exact_dedup_capacity: int = 2_000_000_000,
        exact_dedup_error_rate: float = 0.01,
    ) -> None:
        # The default capacity and error rate allocate a fixed ~2.4GB Bloom filter.
        self._seen_exact = BloomFilter(exact_dedup_capacity, exact_dedup_error_rate)
        self._lsh = MinHashLSH(threshold=near_dup_threshold, num_perm=num_perm)
        self._num_perm = num_perm
        self._ngram_size = ngram_size
        self._min_words_for_near_dup = min_words_for_near_dup
        self._next_id = 0

    def _minhash(self, text: str) -> MinHash:
        mh = MinHash(num_perm=self._num_perm)
        for s in ngrams.word_ngrams(text, self._ngram_size):
            mh.update(s.encode("utf-8"))
        return mh

    def is_duplicate(self, text: str) -> bool:
        """Return True for an exact or near duplicate, else index the text."""
        h1, h2 = _exact_hash_pair(text)
        if self._seen_exact.might_contain(h1, h2):
            return True
        # Recorded even for near duplicates, which never enter the LSH index, to catch later exact repeats.
        self._seen_exact.add(h1, h2)

        words = ngrams.normalize_words(text)
        if len(words) < self._min_words_for_near_dup:
            return False

        mh = self._minhash(text)
        if self._lsh.query(mh):
            return True
        self._lsh.insert(str(self._next_id), mh)
        self._next_id += 1
        return False
