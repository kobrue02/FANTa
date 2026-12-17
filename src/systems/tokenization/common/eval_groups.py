"""Eval-group loading shared by the BLT, HF and Claude evaluate scripts."""

import argparse
from typing import Any

from common.data.sources import eval_sources, oldi_data
from common.data.languages import lang_codes

EvalGroups = list[dict[str, str]]


def load_eval_groups(args: argparse.Namespace, quick_test_groups: Any) -> EvalGroups:
    """Returns the eval groups for args.eval_data_source."""
    num_groups = getattr(args, "num_groups", None)
    if args.eval_data_source == "synthetic":
        return quick_test_groups[:num_groups] if num_groups else quick_test_groups
    if args.eval_data_source == "indigenous_panel":
        cap = getattr(args, "max_samples_per_pair", None)
        groups = list(eval_sources.stream_indigenous_panel(config="all", max_samples_per_pair=cap))
        return groups[:num_groups] if num_groups else groups  # type: ignore[return-value]
    loader = oldi_data.load_bouquet_test if args.eval_data_source == "bouquet_test" else oldi_data.load_bouquet_dev
    groups = loader("all")
    if getattr(args, "languages_file", None):
        keep = set(lang_codes.read_keyset(args.languages_file))
        groups = [g2 for g2 in ({lang: text for lang, text in g.items() if lang in keep} for g in groups) if g2]
    return groups[:num_groups] if num_groups else groups  # type: ignore[return-value]
