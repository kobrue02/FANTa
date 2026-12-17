"""Opt-in gold morphology sources beyond MorphyNet and SIGMORPHON."""

import csv
import hashlib
import json
import re
import tarfile
from collections.abc import Iterable
from typing import Any

import requests

GoldWords = dict[str, tuple[list[str], str]]

TAG_SADILAR_SURFACE = "sadilar_nchlt_surface"
TAG_SADILAR_CANONICAL = "sadilar_nchlt_canonical"
TAG_CRODERIV = "unisegments_croderiv"
TAG_KCIS = "unisegments_kcis"
TAG_PERSEGLEX = "unisegments_perseglex"
TAG_MORPHSCORE = "morphscore_ud"

# tag -> licence, non-commercial flag, quality note
SOURCE_INFO: dict[str, dict[str, Any]] = {
    TAG_SADILAR_SURFACE: {"licence": "CC BY 4.0", "noncommercial": False, "quality": "human-checked; morphs concatenate",
                          "attribution": "CTexT (North-West University) and SADiLaR, NCHLT morphological annotation"},
    TAG_SADILAR_CANONICAL: {"licence": "CC BY 4.0", "noncommercial": False, "quality": "human-checked; canonical morphs (no concatenation)",
                            "attribution": "CTexT (North-West University) and SADiLaR, NCHLT morphological annotation"},
    TAG_CRODERIV: {"licence": "CC BY-SA 3.0", "noncommercial": False, "quality": "human-built verb lexicon (CroDeriV)",
                   "attribution": "Sojat et al. 2014 via UniSegments 1.0"},
    TAG_KCIS: {"licence": "CC BY-NC 4.0", "noncommercial": True, "quality": "treebank morphology (KCIS, IIIT-H)",
               "attribution": "Rao et al. 2014; Bhat et al. 2017 via UniSegments 1.0"},
    TAG_PERSEGLEX: {"licence": "CC BY-NC-SA 4.0", "noncommercial": True, "quality": "lexicon segmentation (PerSegLex 0.5)",
                    "attribution": "Ansari et al. 2019 via UniSegments 1.0"},
    TAG_MORPHSCORE: {"licence": "CC BY-SA 4.0", "noncommercial": False,
                     "quality": "heuristic UD-based inflectional split (stem from lemma); not human-checked",
                     "attribution": "Arnett et al., MorphScore (HF catherinearnett/morphscore), derived from UD treebanks"},
}

_DSPACE_PID = "{api}/pid/find"
ORIGINS: dict[tuple[str, str], str] = {}  # (language, tag) -> origin note; reset per run


def _sha1_key(lang: str, word: str) -> bytes:
    return hashlib.sha1(f"{lang}\x00{word}".encode("utf-8")).digest()


def _sample(lang: str, words: GoldWords, max_words: int) -> GoldWords:
    keep = sorted(words, key=lambda w: _sha1_key(lang, w))[:max_words]
    return {w: words[w] for w in keep}


def _dspace_files(api: str, handle: str, timeout: int) -> list[tuple[str, str]]:
    """Return (file name, URL) of the ORIGINAL bundle of a DSpace 7 handle."""
    item = requests.get(_DSPACE_PID.format(api=api), params={"id": f"hdl:{handle}"}, timeout=timeout)
    item.raise_for_status()
    bundles = requests.get(item.json()["_links"]["bundles"]["href"], timeout=timeout).json()["_embedded"]["bundles"]
    files: list[tuple[str, str]] = []
    for bundle in bundles:
        if bundle["name"] != "ORIGINAL":
            continue
        for bs in requests.get(bundle["_links"]["bitstreams"]["href"], timeout=timeout).json()["_embedded"]["bitstreams"]:
            files.append((bs["name"], bs["_links"]["content"]["href"]))
    return files


# --- SADiLaR NCHLT morphology (CC BY 4.0), repo.sadilar.org handles 20.500.12185/672..680
SADILAR_API = "https://repo.sadilar.org/server/api"
SADILAR_LANGS = {  # code -> (handle suffix, project code)
    "ssw": ("677", "ssw_Latn"), "xho": ("679", "xho_Latn"), "zul": ("678", "zul_Latn"), "nbl": ("680", "nbl_Latn"),
    "nso": ("675", "nso_Latn"), "sot": ("676", "sot_Latn"), "tsn": ("674", "tsn_Latn"), "ven": ("673", "ven_Latn"),
    "tso": ("672", "tso_Latn"),
}
_SADILAR_SKIP_TAGS = frozenset({"Punc", "Foreign", "ProperName", "Num", "Abbr"})
_SADILAR_SEG = re.compile(r"(.*)\[([^\[\]]+)\]")


def _sadilar_analysis(analysis: str) -> list[tuple[str, str]] | None:
    """Parse 'i[NPrePre9]-n[BPre9]-jongo[NStem]' into (morph, tag) pairs, None if malformed."""
    out = []
    for piece in re.split(r"(?<=\])-", analysis):
        m = _SADILAR_SEG.fullmatch(piece)
        if m is None or not m.group(1):
            return None
        out.append((m.group(1), m.group(2)))
    return out


def parse_sadilar_lines(lines: Iterable[str]) -> dict[str, list[str]]:
    """Parse word/analysis lines, dropping noisy rows and words with conflicting analyses."""
    seen: dict[str, list[str]] = {}
    conflicts: set[str] = set()
    for line in lines:
        parts = line.rstrip("\n").split("\t")
        if line.startswith("<LINE") or len(parts) != 2 or not any(c.isalpha() for c in parts[0]):
            continue
        seg = _sadilar_analysis(parts[1])
        if seg is None or any(tag in _SADILAR_SKIP_TAGS for _m, tag in seg):
            continue
        morphs = [m for m, _t in seg]
        if seen.setdefault(parts[0], morphs) != morphs:
            conflicts.add(parts[0])
    return {w: m for w, m in seen.items() if w not in conflicts and len(m) >= 2}


def sadilar_gold(lang: str, lines: Iterable[str], max_words: int, concat_only: bool = False) -> GoldWords:
    """Sample one language's NCHLT words by sha1, tagging concatenating rows as surface and the rest canonical."""
    words: GoldWords = {}
    for w, morphs in parse_sadilar_lines(lines).items():
        concat = "".join(morphs) == w
        if concat or not concat_only:
            words[w] = (morphs, TAG_SADILAR_SURFACE if concat else TAG_SADILAR_CANONICAL)
    return _sample(lang, words, max_words)


def prepare_sadilar(request_timeout: int = 60, max_words: int = 3000, concat_only: bool = False,
                    **_ignored: Any) -> tuple[dict[str, GoldWords], dict[str, str]]:
    gold: dict[str, GoldWords] = {}
    errors: dict[str, str] = {}
    for code, (handle, lang) in SADILAR_LANGS.items():
        try:
            files = [(n, u) for n, u in _dspace_files(SADILAR_API, f"20.500.12185/{handle}", request_timeout)
                     if n.endswith(".txt") and "README" not in n]
            resp = requests.get(files[0][1], timeout=request_timeout)
            resp.raise_for_status()
            gold[lang] = sadilar_gold(lang, resp.content.decode("utf-8").splitlines(), max_words, concat_only)
            ORIGINS[(lang, TAG_SADILAR_SURFACE)] = ORIGINS[(lang, TAG_SADILAR_CANONICAL)] = f"hdl.handle.net/20.500.12185/{handle}"
        except Exception as e:  # noqa: BLE001  one bad language must not abort the rest
            errors[code] = str(e)
    return gold, errors


# --- UniSegments 1.0 (LINDAT hdl 11234/1-4629, one 137 MB tar.gz)
UNISEG_HANDLE, UNISEG_API = "11234/1-4629", "https://lindat.mff.cuni.cz/repository/server/api"
UNISEG_ARCHIVE = "UniSegments-1.0-public.tar.gz"
UNISEG_RESOURCES = {  # resource dir -> (project code, tag, segmentation column mode)
    "hrv-CroDeriV": ("hrv_Latn", TAG_CRODERIV, "plus"),
    "ben-KCIS": ("ben_Beng", TAG_KCIS, "plus"), "hin-KCIS": ("hin_Deva", TAG_KCIS, "plus"),
    "kan-KCIS": ("kan_Knda", TAG_KCIS, "plus"), "mal-KCIS": ("mal_Mlym", TAG_KCIS, "plus"),
    "mar-KCIS": ("mar_Deva", TAG_KCIS, "plus"),
    "fas-PerSegLex": ("pes_Arab", TAG_PERSEGLEX, "json"),
}


def parse_useg_lines(lines: Iterable[str], mode: str) -> dict[str, list[str]]:
    """Parse .useg rows from the '+' column or the JSON morphemes, keeping unambiguous concatenating words."""
    seen: dict[str, list[str]] = {}
    conflicts: set[str] = set()
    for line in lines:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 5:
            continue
        word = parts[0]
        if mode == "plus":
            morphs = [m.strip() for m in parts[3].split(" + ")] if parts[3].strip() else []
        else:
            try:
                segs = json.loads(parts[4]).get("segmentation", [])
            except ValueError:
                continue
            morphs = [s.get("morpheme", "") for s in segs if s.get("morpheme", "") not in ("X", "0", "")]
        if len(morphs) < 2 or "".join(morphs) != word or not all(morphs):
            continue
        if seen.setdefault(word, morphs) != morphs:
            conflicts.add(word)
    return {w: m for w, m in seen.items() if w not in conflicts}


def prepare_unisegments(request_timeout: int = 60, max_words: int = 3000, include_noncommercial: bool = False,
                        **_ignored: Any) -> tuple[dict[str, GoldWords], dict[str, str]]:
    """Stream the UniSegments archive once, skipping non-commercial resources unless included."""
    errors: dict[str, str] = {}
    wanted = {}
    for res, (lang, tag, mode) in UNISEG_RESOURCES.items():
        if SOURCE_INFO[tag]["noncommercial"] and not include_noncommercial:
            errors[res] = f"SKIPPED: {SOURCE_INFO[tag]['licence']} is non-commercial; pass --include-noncommercial"
        else:
            wanted[res] = (lang, tag, mode)
    gold: dict[str, GoldWords] = {}
    if not wanted:
        return gold, errors
    try:
        urls = dict(_dspace_files(UNISEG_API, UNISEG_HANDLE, request_timeout))
        with requests.get(urls[UNISEG_ARCHIVE], stream=True, timeout=request_timeout) as resp:
            resp.raise_for_status()
            with tarfile.open(fileobj=resp.raw, mode="r|gz") as tar:
                for member in tar:
                    parts = member.name.split("/")
                    if member.isfile() and member.name.endswith(".useg") and len(parts) >= 2 and parts[-2] in wanted:
                        lang, tag, mode = wanted[parts[-2]]
                        lines = (raw.decode("utf-8") for raw in tar.extractfile(member))  # Stream mode: not seekable.
                        words = {w: (m, tag) for w, m in parse_useg_lines(lines, mode).items()}
                        gold[lang] = _sample(lang, words, max_words)
                        ORIGINS[(lang, tag)] = f"UniSegments 1.0 / {parts[-2]}"
    except Exception as e:  # noqa: BLE001
        errors["unisegments"] = str(e)
    return gold, errors


# --- MorphScore (HF catherinearnett/morphscore, CC BY-SA 4.0; UD-derived, heuristic)
MORPHSCORE_BASE = "https://huggingface.co/datasets/catherinearnett/morphscore/resolve/main"
# CSV file stem -> project code. The file name is authoritative: the CSV `language` column is mislabelled
# in places.
MORPHSCORE_LANGS = {
    "abkhaz": "abk_Cyrl", "afrikaans": "afr_Latn", "albanian": "als_Latn", "amharic": "amh_Ethi", "arabic": "arb_Arab",
    "armenian": "hye_Armn", "azerbaijani": "azj_Latn", "bambara": "bam_Latn", "basque": "eus_Latn",
    "belarusian": "bel_Cyrl", "bengali": "ben_Beng", "bhojpuri": "bho_Deva", "breton": "bre_Latn",
    "bulgarian": "bul_Cyrl", "buriat": "bua_Cyrl", "cantonese": "yue_Hant", "catalan": "cat_Latn",
    "cebuano": "ceb_Latn", "croatian": "hrv_Latn", "czech": "ces_Latn", "danish": "dan_Latn", "dutch": "nld_Latn",
    "english": "eng_Latn", "erzya": "myv_Cyrl", "estonian": "ekk_Latn", "finnish": "fin_Latn", "french": "fra_Latn",
    "galician": "glg_Latn", "georgian": "kat_Geor", "german": "deu_Latn", "greek": "ell_Grek", "gujarati": "guj_Gujr",
    "haitian": "hat_Latn", "hebrew": "heb_Hebr", "hindi": "hin_Deva", "hungarian": "hun_Latn", "icelandic": "isl_Latn",
    "indonesian": "ind_Latn", "irish": "gle_Latn", "italian": "ita_Latn", "japanese": "jpn_Jpan", "kazakh": "kaz_Cyrl",
    "kirghiz": "kir_Cyrl", "komi": "kpv_Cyrl", "korean": "kor_Kore", "latgalian": "ltg_Latn", "latvian": "lvs_Latn",
    "ligurian": "lij_Latn", "lithuanian": "lit_Latn", "macedonian": "mkd_Cyrl", "malayalam": "mal_Mlym",
    "mandarin": "cmn_Hans", "manx": "glv_Latn", "marathi": "mar_Deva", "moksha": "mdf_Cyrl", "norwegian": "nob_Latn",
    "occitan": "oci_Latn", "pashto": "pus_Arab", "persian": "pes_Arab", "polish": "pol_Latn",
    "portuguese": "por_Latn_braz1246", "romanian": "ron_Latn", "russian": "rus_Cyrl", "sami": "sme_Latn",
    "sanskrit": "san_Latn", "scottish_gaelic": "gla_Latn", "serbian": "srp_Latn", "sindhi": "snd_Arab",
    "sinhala": "sin_Sinh", "slovak": "slk_Latn", "slovenian": "slv_Latn", "spanish": "spa_Latn", "swedish": "swe_Latn",
    "tagalog": "tgl_Latn", "tamil": "tam_Taml", "tatar": "tat_Cyrl", "thai": "tha_Thai", "turkish": "tur_Latn",
    "uighur": "uig_Arab", "ukrainian": "ukr_Cyrl", "upper_sorbian": "hsb_Latn", "urdu": "urd_Arab", "uzbek": "uzn_Latn",
    "veps": "vep_Latn", "vietnamese": "vie_Latn", "welsh": "cym_Latn", "wolof": "wol_Latn", "yakut": "sah_Cyrl",
}  # Bavarian and Faroese ship empty files and are omitted.
# Heuristic split is meaningless there, so read only if named in languages=.
MORPHSCORE_SKIP = {
    "arabic": "templatic (root-and-pattern); stem-from-lemma chopping is not a morpheme boundary",
    "hebrew": "templatic (root-and-pattern); stem-from-lemma chopping is not a morpheme boundary",
    "mandarin": "isolating, no inflection to split", "cantonese": "isolating, no inflection to split",
    "thai": "isolating, no inflection to split", "vietnamese": "isolating, no inflection to split",
}


def parse_morphscore_rows(rows: Iterable[dict[str, str]]) -> tuple[dict[str, tuple[float, list[str]]], set[str]]:
    """Parse MorphScore CSV rows into ({word: (freq, morphs)}, treebanks), keeping the most frequent row."""
    best: dict[str, tuple[float, list[str]]] = {}
    treebanks: set[str] = set()
    for row in rows:
        word = row.get("wordform", "")
        morphs = [p for p in (row.get("preceding_part", ""), row.get("stem", ""), row.get("following_part", "")) if p]
        if not word or len(morphs) < 2 or "".join(morphs) != word or any(c.isspace() for c in word):
            continue
        try:
            freq = float(row.get("word_freq") or 0)
        except ValueError:
            freq = 0.0
        treebanks.add(row.get("dataset_source", ""))
        if word not in best or freq > best[word][0]:
            best[word] = (freq, morphs)
    return best, treebanks


def morphscore_gold(lang: str, best: dict[str, tuple[float, list[str]]], max_words: int, sample: str = "uniform") -> GoldWords:
    """Sample words uniformly by sha1 or by frequency."""
    if sample not in ("uniform", "frequency"):
        raise ValueError(f"morphscore sample {sample!r} not in ('uniform', 'frequency')")
    words: GoldWords = {w: (m, TAG_MORPHSCORE) for w, (_f, m) in best.items()}
    if sample == "frequency":
        keep = sorted(best, key=lambda w: (-best[w][0], _sha1_key(lang, w)))[:max_words]
        return {w: words[w] for w in keep}
    return _sample(lang, words, max_words)


def prepare_morphscore(request_timeout: int = 60, max_words: int = 3000, min_words: int = 100,
                       languages: list[str] | None = None, sample: str = "uniform",
                       **_ignored: Any) -> tuple[dict[str, GoldWords], dict[str, str]]:
    """Stream one CSV per language, skipping and reporting languages with too few usable words."""
    gold: dict[str, GoldWords] = {}
    errors: dict[str, str] = {}
    names = list(languages) if languages else [n for n in MORPHSCORE_LANGS if n not in MORPHSCORE_SKIP]
    for name in names:
        try:
            if name not in MORPHSCORE_LANGS:
                raise ValueError(f"unknown MorphScore language {name!r}")
            lang = MORPHSCORE_LANGS[name]
            with requests.get(f"{MORPHSCORE_BASE}/{name}_data.csv", stream=True, timeout=request_timeout) as resp:
                resp.raise_for_status()
                csv.field_size_limit(10**9)
                # iter_lines: TextIOWrapper(resp.raw) hits "I/O operation on closed file" on HF xet CDN responses.
                lines = (line + "\n" for line in resp.iter_lines(decode_unicode=True) if line is not None)
                best, treebanks = parse_morphscore_rows(csv.DictReader(lines))
            if len(best) < min_words:
                errors[name] = f"SKIPPED: only {len(best)} usable words (< {min_words})"
                continue
            gold[lang] = morphscore_gold(lang, best, max_words, sample)
            ORIGINS[(lang, TAG_MORPHSCORE)] = "/".join(sorted(treebanks))
        except Exception as e:  # noqa: BLE001
            errors[name] = str(e)
    return gold, errors


def licences_of(tags: Iterable[str]) -> dict[str, str]:
    """Return tag -> licence for the known tags."""
    return {t: SOURCE_INFO[t]["licence"] for t in tags if t in SOURCE_INFO}
