"""Parity-aware BPE using the official implementation."""

import io
import os

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Whitespace

from common.utils import bytes_utils
from common.utils import vocab as vocab_module
from systems.tokenization.parity_bpe import checkpointed_fit, helpers
from systems.tokenization.parity_bpe.vendor import hf_tokenizer
from systems.tokenization.parity_bpe.vendor import parity_aware_learn_bpe as vendor

# Pretokenizer for fitting only, matching the official CLI default.
_FIT_PRE_TOKENIZER = Sequence([Whitespace(), ByteLevel(use_regex=False)])

# Encoding must not use the fitting chain, which would break span reconstruction.
_ENCODE_PRE_TOKENIZER = ByteLevel(add_prefix_space=False)


def fit_parity_bpe(
    sentences_by_lang: dict[str, list[str | bytes]],
    dev_sentences_by_lang: dict[str, list[str | bytes]],
    vocab_size: int,
    num_global_merges: int = 0,
    use_moving_window: bool = False,
    window_size: int = 100,
    alpha: float = 2,
    min_frequency: int = 2,
    verbose: bool = False,
    checkpoint_dir: str | None = None,
    checkpoint_every: int = 500,
    skip_exhausted_languages: bool = False,
) -> "ParityBPEModel":
    """Fits a ParityBPEModel with the official learn_bpe functions.

    Args:
        dev_sentences_by_lang: small parallel dev corpus used to track compression per language.
    """
    vendor.pre_tokenizer = _FIT_PRE_TOKENIZER  # type: ignore[attr-defined]

    train_grouped, train_sources = helpers.group_sentences_by_normalized_lang(sentences_by_lang)
    dev_grouped, dev_sources = helpers.group_sentences_by_normalized_lang(dev_sentences_by_lang)

    merged_train = {norm: raws for norm, raws in train_sources.items() if len(raws) > 1}
    merged_dev = {norm: raws for norm, raws in dev_sources.items() if len(raws) > 1}
    if merged_train or merged_dev:
        print(
            f"[parity_bpe] language-code normalization merged multiple raw codes into one "
            f"language: {len(merged_train)} on the train side, {len(merged_dev)} on the dev side "
            f"(e.g. train: {dict(list(merged_train.items())[:3])}, dev: {dict(list(merged_dev.items())[:3])})"
        )

    train_langs = set(train_grouped)
    dev_langs = set(dev_grouped)
    usable_langs = sorted(train_langs & dev_langs)
    if not usable_langs:
        raise ValueError(
            "fit_parity_bpe: no language appears in BOTH the training data and the dev set, even "
            f"after code normalization; train languages: {sorted(train_langs)}, dev languages "
            f"({len(dev_langs)} total): {sorted(dev_langs)[:20]}{'...' if len(dev_langs) > 20 else ''}. "
            "Parity-aware BPE needs at least one shared language to compute a compression-rate signal at all."
        )
    dropped_dev_only = dev_langs - train_langs
    if dropped_dev_only:
        print(
            f"[parity_bpe] {len(dropped_dev_only)} dev-set language(s) have no corresponding "
            "training data even after code normalization; excluded (a dev set routinely covers "
            f"more languages than any one training run's --langs subset): "
            f"{sorted(dropped_dev_only)[:10]}{'...' if len(dropped_dev_only) > 10 else ''}"
        )
    train_only = train_langs - dev_langs
    if train_only:
        print(
            f"[parity_bpe] {len(train_only)} training language(s) have no dev-set compression "
            f"signal even after code normalization; excluded from this fit entirely (the "
            f"official implementation's --input/--dev lists are positionally paired, with no way "
            f"to include a training-only language that contributes no dev signal): {sorted(train_only)}"
        )

    infiles = [io.StringIO("\n".join(bytes_utils.to_str(s) for s in train_grouped[lang]) + "\n") for lang in usable_langs]
    devfiles = [io.StringIO("\n".join(bytes_utils.to_str(s) for s in dev_grouped[lang]) + "\n") for lang in usable_langs]

    num_symbols = max(0, vocab_size - len(ByteLevel.alphabet()))
    common_kwargs = dict(
        min_frequency=min_frequency, verbose=verbose, num_global=num_global_merges,
    )
    if checkpoint_dir:
        checkpoint_path = os.path.join(checkpoint_dir, "parity_bpe_fit_checkpoint.pkl")
        os.makedirs(checkpoint_dir, exist_ok=True)
        merges = checkpointed_fit.fit_checkpointed(
            infiles, devfiles, num_symbols,
            use_moving_window=use_moving_window, window_size=window_size, alpha=alpha,
            checkpoint_path=checkpoint_path, checkpoint_every=checkpoint_every,
            skip_exhausted_languages=skip_exhausted_languages,
            **common_kwargs,  # type: ignore[arg-type]
        )
    else:
        if skip_exhausted_languages:
            raise ValueError("skip_exhausted_languages needs checkpoint_dir (it is implemented in the checkpointed fit only)")
        outfile = io.StringIO()
        if use_moving_window:
            vendor.learn_bpe_moving_window(
                infiles, outfile, devfiles, num_symbols, window_size=window_size, alpha=alpha, **common_kwargs
            )
        else:
            vendor.learn_bpe(infiles, outfile, devfiles, num_symbols, **common_kwargs)
        lines = [line for line in outfile.getvalue().splitlines() if line]
        merges = lines[1:] if lines and lines[0].startswith("#version:") else lines

    merge_lines = merges
    vocab = hf_tokenizer.build_vocab_from_merges(merge_lines)
    merge_pairs = [tuple(line.split()) for line in merge_lines]

    tokenizer = Tokenizer(BPE(vocab=vocab, merges=merge_pairs, unk_token=None))
    tokenizer.pre_tokenizer = _ENCODE_PRE_TOKENIZER
    return ParityBPEModel(tokenizer)


class ParityBPEModel:
    """Wrapper around a trained `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def num_parameters(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode_spans(self, raw: str | bytes) -> list[bytes]:
        """Splits a str or bytes sequence into byte spans."""
        encoding = self.tokenizer.encode(bytes_utils.to_str(raw), add_special_tokens=False)
        return [vocab_module.token_to_bytes(tok) for tok in encoding.tokens]
