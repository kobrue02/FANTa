"""Single definition of the pretraining mix sources and shares, free of heavy imports."""

# plan.py source name -> corpora dataset name
DATASET_OF = {"fineweb2": "fineweb2", "wikipedia": "wikipedia", "opus100": "opus100_docs", "fineweb_edu_en": "fineweb_edu_en"}
# Order of prep jobs and plans (matches scripts.mix.plan.SOURCES).
SOURCE_ORDER = ("fineweb_edu_en", "wikipedia", "opus100", "fineweb2")
# Default byte share per plan source.
DEFAULT_SHARES = {"fineweb2": 0.84, "wikipedia": 0.05, "opus100": 0.06, "fineweb_edu_en": 0.05}
SOURCE_OF_DATASET = {v: k for k, v in DATASET_OF.items()}


def english_source(lang: str) -> str:
    """Return the source that supplies a language's text for calibration and eval."""
    return "fineweb_edu_en" if lang == "en" else "fineweb2"
