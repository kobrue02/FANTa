"""BPE vocabulary-size grid search on a sample of the planned mix."""

import argparse
import itertools
import json
import os
import pickle

from common.utils import bytes_utils
from common.utils import atomic_io
from common.data.sources import corpora
from common.data.mix.definition import DATASET_OF
from scripts.mix import plan as mix_plan
from systems.tokenization.bpe.model import fit_bpe


HELDOUT_PREFIX_DOCS = 500  # documents per language held out at the start of every stream (spec heldout role)

SIZES = "50000,100000,128000,200000"
FRACTION = 0.01
MAX_DOC_BYTES = 4096
HIDDEN_SIZE = 2560
FOCUS = "en,de,ru,ar,hi,kn,si,am,sw,cy,yo,qu"


def docs_for(source: str, lang: str, n_bytes: int, skip_docs: int, max_doc_bytes: int, cache_dir: str | None,
             max_docs: int | None = None) -> list[str]:
    """Documents of one source and language after the first `skip_docs`, up to n_bytes or max_docs, cached and extended as needed."""
    path = os.path.join(cache_dir, f"{source}_{lang}_{max_doc_bytes}_{skip_docs}.pkl") if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            cached: list[str] = pickle.load(f)
        if sum(len(d.encode("utf-8")) for d in cached) >= n_bytes or (max_docs is not None and len(cached) >= max_docs):
            return cached if max_docs is None else cached[:max_docs]
    docs, total = [], 0
    for group in itertools.islice(corpora.stream_groups(DATASET_OF[source], langs=[lang]), skip_docs, None if max_docs is None else skip_docs + max_docs):
        text, _ = bytes_utils.truncate_to_max_bytes(group[lang], max_doc_bytes)
        docs.append(text)
        total += len(text.encode("utf-8"))
        if total >= n_bytes:
            break
    if path:
        os.makedirs(cache_dir, exist_ok=True)  # type: ignore[arg-type]
        atomic_io.write_pickle(path, docs)
    return docs


def training_sample(plan: dict[str, dict[str, int]], fraction: float, skip_docs: int, max_doc_bytes: int,
                    cache_dir: str | None, min_bytes: int = 200_000,
                    stops: dict[str, dict[str, int]] | None = None) -> dict[tuple[str, str], list[str]]:
    """Sample a fraction of every planned budget from stream position skip_docs on.

    Args:
        stops: {source: {lang: position}} at or after which no document is used.
    """
    sample = {}
    for source, budgets in plan.items():
        for lang, b in budgets.items():
            n = max(int(b * fraction), min_bytes)
            stop = (stops or {}).get(source, {}).get(lang)
            max_docs = None if stop is None else max(0, stop - skip_docs)
            sample[(source, lang)] = docs_for(source, lang, n, skip_docs, max_doc_bytes, cache_dir, max_docs)
    return sample


def eval_docs(langs: list[str], n_docs: int, max_doc_bytes: int) -> dict[str, list[str]]:
    from scripts.mix import calibrate

    return {lang: calibrate.sample_docs(lang, n_docs, max_doc_bytes) for lang in langs}


def bytes_per_token(tokenizer, docs: list[str]) -> float:
    tokens = sum(len(tokenizer.encode(d, add_special_tokens=False).ids) + 1 for d in docs)  # + eos per document
    return sum(len(d.encode("utf-8")) for d in docs) / tokens


def sweep(plan, sizes, fraction, n_eval_docs, max_doc_bytes, cache_dir, out_dir, hidden_size=2560, untied=True,
          skip_docs=HELDOUT_PREFIX_DOCS):
    """Run the grid search; documents [0, n_eval_docs) score and training starts at position skip_docs."""
    if n_eval_docs > skip_docs:
        raise ValueError(f"--eval-docs {n_eval_docs} reaches past the held-out prefix ({skip_docs} documents): they would be training text")
    sample = training_sample(plan, fraction, skip_docs, max_doc_bytes, cache_dir)
    n_train = sum(len(d.encode("utf-8")) for docs in sample.values() for d in docs)
    print(f"training sample: {n_train / 1e9:.2f} GB over {len(sample)} (source, language) pairs", flush=True)
    langs = sorted(mix_plan.per_language(plan))
    held = eval_docs(langs, n_eval_docs, max_doc_bytes)
    rows: dict[int, dict] = {}
    for size in sizes:
        model = fit_bpe((d for docs in sample.values() for d in docs), size)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            model.tokenizer.save(os.path.join(out_dir, f"bpe_{size // 1000}k.json"))
        bpt = {lang: bytes_per_token(model.tokenizer, docs) for lang, docs in held.items() if docs}
        total_tokens = mix_plan.expected_tokens(plan, bpt, default=sum(bpt.values()) / len(bpt))
        embed = size * hidden_size * (2 if untied else 1)
        rows[size] = {"bytes_per_token": bpt, "plan_tokens": total_tokens, "embedding_params": embed}
        print(f"trained {size:,}: plan needs {total_tokens / 1e9:.2f}B tokens, embeddings {embed / 1e6:,.0f}M params", flush=True)
    return rows


def render(rows: dict[int, dict], focus: list[str]) -> str:
    sizes = sorted(rows)
    base = sizes[0]
    head = f"{'':16s}" + "".join(f"{s // 1000:>9d}k" for s in sizes)
    lines = [head]
    for lang in focus:
        cells = "".join(f"{rows[s]['bytes_per_token'].get(lang, float('nan')):>10.2f}" for s in sizes)
        lines.append(f"{lang + ' B/token':16s}{cells}")
    lines.append(f"{'plan tokens (B)':16s}" + "".join(f"{rows[s]['plan_tokens'] / 1e9:>10.2f}" for s in sizes))
    lines.append(f"{'vs ' + str(base // 1000) + 'k':16s}" + "".join(f"{rows[s]['plan_tokens'] / rows[base]['plan_tokens'] - 1:>+10.1%}" for s in sizes))
    lines.append(f"{'embed params (M)':16s}" + "".join(f"{rows[s]['embedding_params'] / 1e6:>10,.0f}" for s in sizes))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="BPE vocabulary size grid search on a sample of the mix.")
    p.add_argument("--plan", required=True, help="Plan JSON from plan.py.")
    p.add_argument("--eval-docs", type=int, default=200, help="Held-out scoring documents per language.")
    p.add_argument("--out-dir", default=None, help="Where to save the BPE tokenizers.")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    with open(args.plan) as f:
        plan = json.load(f)["sources"]
    rows = sweep(plan, [int(s) for s in SIZES.split(",")], FRACTION, args.eval_docs, MAX_DOC_BYTES,
                 None, args.out_dir, HIDDEN_SIZE, skip_docs=HELDOUT_PREFIX_DOCS)
    print("\n" + render(rows, FOCUS.split(",")))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({str(k): v for k, v in rows.items()}, f, indent=1)


if __name__ == "__main__":
    main()
