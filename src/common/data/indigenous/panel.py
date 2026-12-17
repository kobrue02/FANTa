"""Curated Indigenous language pairs (anchor en or es) for tokenizer-fairness comparison."""

PAIRS = {
    "crk-en": {
        "language": "Plains Cree",
        "code": "crk",
        "anchor": "en",
        "family": "Algonquian",
        "morphology": "polysynthetic",
        "loader": "hf_cree",
    },
    "iu-en": {
        "language": "Inuktitut",
        "code": "iu",
        "anchor": "en",
        "family": "Eskimo-Aleut",
        "morphology": "polysynthetic",
        "loader": "nrc_hansard",
    },
    "nah-es": {
        "language": "Nahuatl",
        "code": "nah",
        "anchor": "es",
        "family": "Uto-Aztecan",
        "morphology": "polysynthetic",
        "loader": "americasnlp",
        "dir": "nahuatl-spanish",
    },
    "hch-es": {
        "language": "Wixarika (Huichol)",
        "code": "hch",
        "anchor": "es",
        "family": "Uto-Aztecan",
        "morphology": "polysynthetic",
        "loader": "americasnlp",
        "dir": "wixarika-spanish",
    },
    "oto-es": {
        "language": "Hñähñu (Otomi)",
        "code": "oto",
        "anchor": "es",
        "family": "Oto-Manguean",
        "morphology": "agglutinative",  # Not standardly polysynthetic.
        "loader": "americasnlp",
        "dir": "hñähñu-spanish",
    },
    "gn-es": {
        "language": "Guaraní",
        "code": "gn",
        "anchor": "es",
        "family": "Tupian",
        "morphology": "agglutinative",
        "loader": "americasnlp",
        "dir": "guarani-spanish",
    },
    "bzd-es": {
        "language": "Bribri",
        "code": "bzd",
        "anchor": "es",
        "family": "Chibchan",
        "morphology": "polysynthetic",
        "loader": "americasnlp",
        "dir": "bribri-spanish",
    },
    "quy-es": {
        "language": "Quechua (Ayacucho)",
        "code": "quy",
        "anchor": "es",
        "family": "Quechuan",
        "morphology": "agglutinative",
        "loader": "americasnlp",
        "dir": "quechua-spanish",
    },
    "aym-es": {
        "language": "Aymara",
        "code": "aym",
        "anchor": "es",
        "family": "Aymaran",
        "morphology": "agglutinative",
        "loader": "americasnlp",
        "dir": "aymara-spanish",
    },
    "tar-es": {
        "language": "Rarámuri",
        "code": "tar",
        "anchor": "es",
        "family": "Uto-Aztecan",
        "morphology": "polysynthetic",
        "loader": "americasnlp",
        "dir": "raramuri-spanish",
    },
    "shp-es": {
        "language": "Shipibo-Konibo",
        "code": "shp",
        "anchor": "es",
        "family": "Panoan",
        "morphology": "polysynthetic",
        "loader": "americasnlp",
        "dir": "shipibo_konibo-spanish",
    },
    "cni-es": {
        "language": "Asháninka",
        "code": "cni",
        "anchor": "es",
        "family": "Arawakan",
        "morphology": "polysynthetic",
        "loader": "americasnlp",
        "dir": "ashaninka-spanish",
    },
    "chr-en": {
        "language": "Cherokee",
        "code": "chr",
        "anchor": "en",
        "family": "Iroquoian",
        "morphology": "polysynthetic",
        "loader": "chren",
    },
    "mi-en": {
        "language": "Māori",
        "code": "mi",
        "anchor": "en",
        "family": "Polynesian",
        "morphology": "agglutinative",  # Nearest group available.
        "loader": "hf_csv",
    },
    "arn-es": {
        "language": "Mapudungun",
        "code": "arn",
        "anchor": "es",
        "family": "Araucanian",
        "morphology": "polysynthetic",
        "loader": "mapudungun",
    },
}

AMERICASNLP_REPO = "AmericasNLP/americasnlp2021"
AMERICASNLP_BRANCH = "main"

HF_CREE_REPO = "KonradBRG/plains-cree-figurative"

NRC_HANSARD_URL = (
    "https://nrc-digital-repository.canada.ca/eng/view/dataset/"
    "?id=c7e34fa7-7629-43c2-bd6d-19b32bf64f60"
)
NRC_HANSARD_ARCHIVE_ROOT = "Nunavut-Hansard-Inuktitut-English-Parallel-Corpus-3.0"

CHREN_REPO = "ZhangShiyue/ChrEn"
CHREN_BRANCH = "main"

MAORI_HF_REPO = "jinglishi0206/Maori_English_New_Zealand"

MAPUDUNGUN_REPO = "mingjund/mapudungun-corpus"
MAPUDUNGUN_BRANCH = "master"
