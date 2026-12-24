"""A4 §2.5 — NSFW and toxic speech classification."""

from functools import lru_cache
from pathlib import Path

import fasttext

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
NSFW_PATH = DATA_DIR / "dolma_fasttext_nsfw_jigsaw_model.bin"
TOXIC_PATH = DATA_DIR / "dolma_fasttext_hatespeech_jigsaw_model.bin"


@lru_cache(maxsize=2)
def _get_model(model_path: Path):
    model = fasttext.load_model(str(model_path))
    return model


def _classify(text: str, model_path: Path) -> tuple[str, float]:
    model = _get_model(model_path)
    text = text.replace("\n", " ")
    label, top = model.predict(text)
    label = label[0].removeprefix("__label__")
    top = min(1.0, max(0.0, float(top[0])))
    return (label, top)


def classify_nsfw(text: str) -> tuple[str, float]:
    return _classify(text, NSFW_PATH)


def classify_toxic_speech(text: str) -> tuple[str, float]:
    return _classify(text, TOXIC_PATH)
