"""FineWeb-2 reader streaming per-language configs as {lang: text}."""
# FineWeb-2 has no English; the native script is preferred and macrolanguage codes map to the config that exists.

import os
from collections.abc import Iterator

import datasets as hf_datasets

REPO = "HuggingFaceFW/fineweb-2"
SPLIT_ENV = "FINEWEB2_SPLIT"  # "test" is FineWeb-2's held-out split (~1000 docs/language), for languages whose train split was used up.

CODE_TO_CONFIG: dict[str, str] = {
    "af": "afr_Latn", "als": "als_Latn", "am": "amh_Ethi", "ar": "arb_Arab",
    "as": "asm_Beng", "az": "azj_Latn", "azb": "azb_Arab", "ba": "bak_Cyrl",
    "be": "bel_Cyrl", "bg": "bul_Cyrl", "bn": "ben_Beng", "bo": "bod_Tibt",
    "br": "bre_Latn", "bs": "bos_Latn", "ca": "cat_Latn", "ce": "che_Cyrl",
    "ceb": "ceb_Latn", "ckb": "ckb_Arab", "cs": "ces_Latn", "cy": "cym_Latn",
    "da": "dan_Latn", "de": "deu_Latn", "dv": "div_Thaa", "el": "ell_Grek",
    "es": "spa_Latn", "et": "ekk_Latn", "eu": "eus_Latn", "fa": "fas_Arab",
    "fi": "fin_Latn", "fr": "fra_Latn", "fy": "fry_Latn", "ga": "gle_Latn",
    "gd": "gla_Latn", "gl": "glg_Latn", "gom": "gom_Deva", "gu": "guj_Gujr",
    "he": "heb_Hebr", "hi": "hin_Deva", "hr": "hrv_Latn", "ht": "hat_Latn",
    "hu": "hun_Latn", "hy": "hye_Armn", "id": "ind_Latn", "ilo": "ilo_Latn",
    "is": "isl_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "jv": "jav_Latn",
    "ka": "kat_Geor", "kk": "kaz_Cyrl", "km": "khm_Khmr", "kn": "kan_Knda",
    "ko": "kor_Hang", "ky": "kir_Cyrl", "li": "lim_Latn", "lo": "lao_Laoo",
    "lt": "lit_Latn", "lv": "lvs_Latn", "mai": "mai_Deva", "mg": "plt_Latn",
    "min": "min_Latn", "mk": "mkd_Cyrl", "ml": "mal_Mlym", "mn": "khk_Cyrl",
    "mr": "mar_Deva", "ms": "zsm_Latn", "mt": "mlt_Latn", "my": "mya_Mymr",
    "ne": "npi_Deva", "nl": "nld_Latn", "no": "nob_Latn", "or": "ory_Orya",
    "pa": "pan_Guru", "pl": "pol_Latn", "pt": "por_Latn", "qu": "quy_Latn",
    "rm": "roh_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl", "scn": "scn_Latn",
    "sd": "snd_Arab", "si": "sin_Sinh", "sk": "slk_Latn", "sl": "slv_Latn",
    "so": "som_Latn", "sr": "srp_Cyrl", "su": "sun_Latn", "sv": "swe_Latn",
    "sw": "swh_Latn", "ta": "tam_Taml", "te": "tel_Telu", "tg": "tgk_Cyrl",
    "th": "tha_Thai", "tl": "fil_Latn", "tr": "tur_Latn", "tt": "tat_Cyrl",
    "ug": "uig_Arab", "uk": "ukr_Cyrl", "ur": "urd_Arab", "uz": "uzn_Latn",
    "vi": "vie_Latn", "war": "war_Latn", "wuu": "wuu_Hani", "yi": "ydd_Hebr",
    "yo": "yor_Latn", "zh": "cmn_Hani",
}
LANGS = list(CODE_TO_CONFIG)


def _rows(config: str, columns_only: bool):
    split = os.environ.get(SPLIT_ENV, "train")
    if columns_only:
        # Some parquet files (scn, wuu, ...) have a column the dataset card does not declare, so the card-based
        # loader fails to cast; read the files directly and keep only `text`.
        return hf_datasets.load_dataset(
            "parquet", data_files=f"hf://datasets/{REPO}/data/{config}/{split}/*.parquet", split="train", streaming=True,
            columns=["text"])
    return hf_datasets.load_dataset(REPO, name=config, split=split, streaming=True)


def stream_single(lang: str) -> Iterator[dict[str, str]]:
    """Stream one language's train rows, falling back to the text column alone on a schema CastError."""
    config = CODE_TO_CONFIG[lang]
    yielded = False
    try:
        for row in _rows(config, columns_only=False):
            if row.get("text"):
                yielded = True
                yield {lang: row["text"]}
        return
    except hf_datasets.table.CastError:
        if yielded:
            raise
    for row in _rows(config, columns_only=True):
        if row.get("text"):
            yield {lang: row["text"]}
