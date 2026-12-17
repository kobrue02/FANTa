"""One-time local preparation of the Indigenous panel pairs, one loader per pair."""

import argparse
import csv
import io
import json
import os
import tarfile
import tempfile

import requests
from datasets import load_dataset
from tqdm.auto import tqdm

from common.data.indigenous import panel as indigenous_panel
from common.data.sources import github

# {lang_a: text, lang_b: text}
Pair = dict[str, str]


def _write_pairs_jsonl(path: str, rows: list[Pair]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prepare_cree(output_dir: str) -> dict:
    """Load plains-cree-figurative, combining the gold and silver splits."""
    rows = []
    for config in ("gold", "silver"):
        ds = load_dataset(indigenous_panel.HF_CREE_REPO, config)
        split = next(iter(ds.values()))
        for r in split:
            if r["text_cree"] and r["text_en"]:
                rows.append({"crk": r["text_cree"], "en": r["text_en"]})
    _write_pairs_jsonl(os.path.join(output_dir, "crk-en.jsonl"), rows)
    return {"num_pairs": len(rows), "source": f"hf:{indigenous_panel.HF_CREE_REPO}", "license": "CC-BY-4.0"}


def _extract_nrc_hansard_test_split(tgz_path: str) -> list[Pair]:
    """Extract the test split from a local .tgz, separate so tests avoid the ~202MB download."""
    en_member = f"{indigenous_panel.NRC_HANSARD_ARCHIVE_ROOT}/split/test.en"
    iu_member = f"{indigenous_panel.NRC_HANSARD_ARCHIVE_ROOT}/split/test.iu"
    with tarfile.open(tgz_path, "r:gz") as tar:
        # The extractfile stub returns IO | None, but these are real files.
        en_text = tar.extractfile(en_member).read().decode("utf-8").splitlines()  # type: ignore[union-attr]
        iu_text = tar.extractfile(iu_member).read().decode("utf-8").splitlines()  # type: ignore[union-attr]
    if len(en_text) != len(iu_text):
        raise ValueError(
            f"Nunavut Hansard test split line count mismatch: {len(en_text)} en vs "
            f"{len(iu_text)} iu; expected these to be line-aligned 1:1"
        )
    return [{"iu": iu, "en": en} for en, iu in zip(en_text, iu_text) if en and iu]


def _prepare_inuktitut(output_dir: str, request_timeout: int = 1800) -> dict:
    """Load the held-out test split of Nunavut Hansard 3.0.1 (13,082 pairs)."""
    with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        resp = requests.get(indigenous_panel.NRC_HANSARD_URL, stream=True, timeout=request_timeout)
        resp.raise_for_status()
        total_mb = int(resp.headers.get("content-length", 0)) // (1 << 20)
        with open(tmp_path, "wb") as f:
            for chunk in tqdm(
                resp.iter_content(chunk_size=1 << 20),
                desc="downloading Nunavut Hansard", unit="MiB", total=total_mb or None,
            ):
                f.write(chunk)
        rows = _extract_nrc_hansard_test_split(tmp_path)
    finally:
        os.remove(tmp_path)

    _write_pairs_jsonl(os.path.join(output_dir, "iu-en.jsonl"), rows)
    return {"num_pairs": len(rows), "source": indigenous_panel.NRC_HANSARD_URL, "license": "CC-BY-4.0"}


def _zip_aligned_lines(
    pair_code: str, code_a: str, lines_a: list[str], code_b: str, lines_b: list[str], label: str
) -> list[Pair]:
    """Zip two line-aligned files into rows, dropping empty sides."""
    if len(lines_a) != len(lines_b):
        raise ValueError(
            f"{pair_code}: line count mismatch ({len(lines_a)} {code_a} vs "
            f"{len(lines_b)} {code_b}); expected {label} to be line-aligned 1:1"
        )
    return [{code_a: a, code_b: b} for a, b in zip(lines_a, lines_b) if a and b]


def _prepare_americasnlp_pair(pair_code: str, meta: dict, output_dir: str, request_timeout: int = 60) -> dict:
    """Load one AmericasNLP 2021 language from its line-aligned train files."""
    base = f"data/{meta['dir']}"
    indigenous_lines = github.fetch_raw_lines(
        indigenous_panel.AMERICASNLP_REPO, indigenous_panel.AMERICASNLP_BRANCH, f"{base}/train.{meta['code']}", request_timeout
    )
    spanish_lines = github.fetch_raw_lines(indigenous_panel.AMERICASNLP_REPO, indigenous_panel.AMERICASNLP_BRANCH, f"{base}/train.es", request_timeout)
    rows = _zip_aligned_lines(
        pair_code, meta["code"], indigenous_lines, "es", spanish_lines, f"train.{meta['code']}/train.es"
    )
    _write_pairs_jsonl(os.path.join(output_dir, f"{pair_code}.jsonl"), rows)
    return {
        "num_pairs": len(rows),
        "source": f"https://raw.githubusercontent.com/{indigenous_panel.AMERICASNLP_REPO}/{indigenous_panel.AMERICASNLP_BRANCH}/{base}/train.{{{meta['code']},es}}",
        "license": "see AmericasNLP 2021 shared task's own per-language README",
    }


def _prepare_chren(output_dir: str, request_timeout: int = 60) -> dict:
    """Load ChrEn train, dev and test (out_dev/out_test are a different distribution)."""
    rows = []
    for split in ("train", "dev", "test"):
        base = f"data/parallel/{split}"
        chr_lines = github.fetch_raw_lines(indigenous_panel.CHREN_REPO, indigenous_panel.CHREN_BRANCH, f"{base}.chr", request_timeout)
        en_lines = github.fetch_raw_lines(indigenous_panel.CHREN_REPO, indigenous_panel.CHREN_BRANCH, f"{base}.en", request_timeout)
        rows.extend(_zip_aligned_lines("chr-en", "chr", chr_lines, "en", en_lines, f"{split}.chr/{split}.en"))
    _write_pairs_jsonl(os.path.join(output_dir, "chr-en.jsonl"), rows)
    return {
        "num_pairs": len(rows),
        "source": (
            f"https://raw.githubusercontent.com/{indigenous_panel.CHREN_REPO}/{indigenous_panel.CHREN_BRANCH}/"
            "data/parallel/{train,dev,test}.{chr,en}"
        ),
        "license": "none declared in source repo; academic research release, cite Zhang et al. 2020",
    }


def _parse_maori_csv(text: str) -> list[Pair]:
    """Parse teara-en-mi.csv, dropping rows with empty columns."""
    reader = csv.DictReader(io.StringIO(text))
    return [{"mi": r["mi"], "en": r["en"]} for r in reader if r["mi"] and r["en"]]


def _prepare_maori(output_dir: str, request_timeout: int = 60) -> dict:
    """Load the Maori_English_New_Zealand CSV from HF."""
    url = f"https://huggingface.co/datasets/{indigenous_panel.MAORI_HF_REPO}/resolve/main/teara-en-mi.csv"
    resp = requests.get(url, timeout=request_timeout)
    resp.raise_for_status()
    rows = _parse_maori_csv(resp.text)
    _write_pairs_jsonl(os.path.join(output_dir, "mi-en.jsonl"), rows)
    return {
        "num_pairs": len(rows),
        "source": url,
        "license": "CC-BY-NC-3.0 (research use only, per dataset card)",
    }


def _parse_mapudungun_transcript(lines: list[str]) -> list[Pair]:
    """Parse one AVENUE M:/C: transcript into rows."""
    rows = []
    m_lines: list[str] = []
    c_lines: list[str] = []

    def flush() -> None:
        if m_lines and len(m_lines) == len(c_lines):
            rows.append({"arn": " ".join(m_lines), "es": " ".join(c_lines)})
        m_lines.clear()
        c_lines.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped.startswith(";"):
            continue
        elif stripped.startswith("M:"):
            m_lines.append(stripped[2:].strip())
        elif stripped.startswith("C:"):
            c_lines.append(stripped[2:].strip())
        # Other lines are utterance-ID headers.
    flush()
    return [r for r in rows if r["arn"] and r["es"]]


def _list_github_dir_filenames(repo: str, path: str, branch: str, request_timeout: int = 60) -> list[str]:
    """Return case-correct filenames of a GitHub directory via the Contents API."""
    url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}"
    resp = requests.get(url, timeout=request_timeout)
    resp.raise_for_status()
    return [item["name"] for item in resp.json() if item["type"] == "file"]


def _normalize_mapudungun_filename(name: str) -> str:
    """Normalize case and whitespace so listed names match the actual files."""
    return name.replace(" ", "").lower()


def _prepare_mapudungun(output_dir: str, request_timeout: int = 60) -> dict:
    """Combine the AVENUE train, dev and test file lists, skipping unresolvable names with a warning."""
    actual_files = _list_github_dir_filenames(indigenous_panel.MAPUDUNGUN_REPO, "translation-clean", indigenous_panel.MAPUDUNGUN_BRANCH, request_timeout)
    by_normalized = {
        _normalize_mapudungun_filename(name[:-4]): name for name in actual_files if name.endswith(".txt")
    }

    filenames: list[str] = []
    for split_list in ("training_files.txt", "dev_files.txt", "test_files.txt"):
        lines = github.fetch_raw_lines(
            indigenous_panel.MAPUDUNGUN_REPO, indigenous_panel.MAPUDUNGUN_BRANCH, f"dataset_splits/mt/{split_list}", request_timeout
        )
        filenames.extend(name.strip() for name in lines if name.strip())

    rows = []
    unresolved = []
    for name in filenames:
        actual_name = by_normalized.get(_normalize_mapudungun_filename(name))
        if actual_name is None:
            unresolved.append(name)
            continue
        lines = github.fetch_raw_lines(
            indigenous_panel.MAPUDUNGUN_REPO, indigenous_panel.MAPUDUNGUN_BRANCH, f"translation-clean/{actual_name}", request_timeout
        )
        rows.extend(_parse_mapudungun_transcript(lines))
    if unresolved:
        print(
            f"  arn-es: {len(unresolved)} of {len(filenames)} listed transcripts have no matching file in "
            f"translation-clean/ even after normalization; skipped (likely source-repo typos): {unresolved}"
        )

    _write_pairs_jsonl(os.path.join(output_dir, "arn-es.jsonl"), rows)
    return {
        "num_pairs": len(rows),
        "source": (
            f"https://raw.githubusercontent.com/{indigenous_panel.MAPUDUNGUN_REPO}/{indigenous_panel.MAPUDUNGUN_BRANCH}/"
            f"translation-clean/ ({len(filenames) - len(unresolved)} of {len(filenames)} files listed "
            "under dataset_splits/mt/ resolved)"
        ),
        "license": "CC-BY-NC-SA-3.0 (research use only, ShareAlike; see source repo's License.txt)",
    }


def prepare_indigenous_panel(output_dir: str, pairs: list[str] | None = None) -> dict:
    """Prepare the given pairs (default all), write metadata.json and return it."""
    os.makedirs(output_dir, exist_ok=True)
    pair_codes = list(pairs) if pairs else list(indigenous_panel.PAIRS)
    unknown = set(pair_codes) - set(indigenous_panel.PAIRS)
    if unknown:
        raise ValueError(f"unknown pair(s) {sorted(unknown)}; choose from {sorted(indigenous_panel.PAIRS)}")

    metadata = {}
    for pair_code in tqdm(pair_codes, desc="indigenous_panel pairs", unit="pair"):
        meta = indigenous_panel.PAIRS[pair_code]
        if meta["loader"] == "hf_cree":
            info = _prepare_cree(output_dir)
        elif meta["loader"] == "nrc_hansard":
            info = _prepare_inuktitut(output_dir)
        elif meta["loader"] == "americasnlp":
            info = _prepare_americasnlp_pair(pair_code, meta, output_dir)
        elif meta["loader"] == "chren":
            info = _prepare_chren(output_dir)
        elif meta["loader"] == "hf_csv":
            info = _prepare_maori(output_dir)
        elif meta["loader"] == "mapudungun":
            info = _prepare_mapudungun(output_dir)
        else:
            raise ValueError(f"{pair_code}: unknown loader {meta['loader']!r}")
        metadata[pair_code] = {
            **info,
            "language": meta["language"],
            "anchor": meta["anchor"],
            "family": meta["family"],
            "morphology": meta["morphology"],
        }
        print(f"  {pair_code}: {info['num_pairs']:,} pairs")

    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(metadata)} pair(s) to {output_dir!r} (see metadata.json for per-pair detail)")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-time download+convert of common.data.indigenous.panel's curated pairs into local JSONL."
    )
    parser.add_argument("--output-dir", type=str, default="data/indigenous_panel")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    prepare_indigenous_panel(args.output_dir)


if __name__ == "__main__":
    main()
