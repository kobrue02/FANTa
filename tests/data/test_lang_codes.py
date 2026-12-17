"""Parallel-pair language codes resolve to canonical codes."""

from common.data.languages import lang_codes as lc


def test_opus100_pairs_resolve_to_the_non_english_side():
    assert lc.normalize("en-af", "opus100_pair").canonical == "af"
    assert lc.normalize("kn-en", "opus100_pair").canonical == "kn"
    assert lc.normalize("nb-en", "opus100_pair").canonical == "no"
    assert lc.normalize("en-en", "opus100_pair").status == "ambiguous"
    assert lc.normalize("af-de", "opus100_pair").status == "ambiguous"
