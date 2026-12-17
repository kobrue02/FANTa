"""Stream-combining helpers for the data sources."""

from collections.abc import Callable, Iterable, Iterator


# One parallel group, language -> text.
Group = dict[str, str]


def interleave(iterators: Iterable[Iterator[Group]]) -> Iterator[Group]:
    """Interleave iterators one item at a time, dropping exhausted ones."""
    active = list(iterators)
    while active:
        for it in list(active):
            try:
                yield next(it)
            except StopIteration:
                active.remove(it)


def interleave_by_language(
    iterators_by_lang: dict[str, Iterator[Group]], is_lang_done: Callable[[str], bool] | None = None
) -> Iterator[Group]:
    """Like `interleave`, but drop a language once `is_lang_done`, freeing the memory its HF stream accumulates."""
    active = dict(iterators_by_lang)
    while active:
        for lang in list(active):
            if is_lang_done is not None and is_lang_done(lang):
                del active[lang]
                continue
            try:
                yield next(active[lang])
            except StopIteration:
                del active[lang]
