"""A4 §2.7(b) — Predict the source label and its confidence."""

from functools import lru_cache
from pathlib import Path

import fasttext

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "quality.bin"


def normalize_document(text: str) -> str:
    """Use one line per document and remove embedded fastText label markers."""
    return " ".join(text.replace("__label__", " ").split())


@lru_cache(maxsize=1)
def _get_model():
    return fasttext.load_model(str(MODEL_PATH))


def classify_quality(text: str) -> tuple[str, float]:
    """Return the predicted source (wiki or cc) and confidence in that label."""
    labels, scores = _get_model().predict(normalize_document(text))
    return labels[0].removeprefix("__label__"), min(1.0, max(0.0, float(scores[0])))
