"""Induce functions in the per-language shape the evaluators expect."""

from collections.abc import Callable, Iterable

import torch

from systems.tokenization.manta import induction
from systems.tokenization.manta.helpers import Device

InduceFn = Callable[[bytes], list[bytes]]


def induce_fn(model: torch.nn.Module, device: Device) -> InduceFn:
    """Returns a bytes -> spans function for a neural model."""
    return lambda raw: induction.induce_spans(model, raw, device)


def induce_fn_by_lang(model: torch.nn.Module, device: Device, langs: Iterable[str]) -> dict[str, InduceFn]:
    """One shared neural induce function per language."""
    fn = induce_fn(model, device)
    return {lang: fn for lang in langs}


def native_induce_fn_by_lang(induce_spans: Callable[..., list[bytes]], model: object, langs: Iterable[str]) -> dict[str, InduceFn]:
    """One induce function per language for tokenizers that need no device."""
    fn: InduceFn = lambda raw: induce_spans(model, raw)  # noqa: E731
    return {lang: fn for lang in langs}
