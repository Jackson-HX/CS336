"""A4 §2.3(a) — Language identification."""

from functools import lru_cache
from pathlib import Path

import fasttext

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "lid.176.bin"

@lru_cache(maxsize=1)
def _get_model():
    """Return the language classifier, reusing it across documents."""
    # TODO: Load the model from MODEL_PATH and avoid repeated loads.
    model = fasttext.load_model(str(MODEL_PATH))
    return model


def identify_language(text: str) -> tuple[str, float]:
    """Return the document's top language code and confidence score."""
    # TODO: Handle multiline input as one document.
    # TODO: Get the classifier and request its top prediction.
    # TODO: Return a short language code and a Python float.
    my_mod = _get_model()
    labels, scores = my_mod.predict(text.replace("\n", " "))
    language = labels[0].removeprefix("__label__")

    return (language, min(1.0, max(0.0, float(scores[0]))))
