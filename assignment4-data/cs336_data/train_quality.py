"""A4 §2.7(a) — Train locally with uv run python -m cs336_data.train_quality."""

from collections.abc import Iterator
from pathlib import Path
from random import Random

import fasttext
from fastwarc.warc import ArchiveIterator, WarcRecordType

from .extract import extract_text_from_html_bytes
from .langid import identify_language
from .quality import MODEL_PATH, normalize_document

DATA_DIR = MODEL_PATH.parent
WIKI_WARC = DATA_DIR / "wiki_references.warc.gz"
CC_WARC = DATA_DIR / "common_crawl.warc.gz"
TRAIN_PATH = DATA_DIR / "quality_train.txt"
VALID_PATH = DATA_DIR / "quality_valid.txt"


def iter_documents(warc_path: Path) -> Iterator[str]:
    """Stream nonempty HTML documents from either compressed archive."""
    with warc_path.open("rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.response):
            headers = record.http_headers
            if headers is None:
                continue
            content_type = headers.get("Content-Type") or ""
            if content_type.partition(";")[0].strip().lower() != "text/html":
                continue
            body = record.reader.read()
            if not body:
                continue
            try:
                text = extract_text_from_html_bytes(body)
            except UnicodeDecodeError:
                continue
            if text and text.strip():
                yield text.strip()


def format_example(text: str, label: str) -> str:
    """Keep each document on one line and prevent embedded fastText labels."""
    if label not in {"wiki", "cc"}:
        raise ValueError(f"Unknown source: {label}")
    return f"__label__{label} {normalize_document(text)}"


def prepare_data() -> None:
    """Build balanced splits from two local, subsampled WARC archives."""
    sources = {"wiki": WIKI_WARC, "cc": CC_WARC}
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing training archives: " + ", ".join(missing))

    # Match language across sources so it cannot trivially reveal the label.
    # Keep low-quality English pages in the pool for the classifier to learn from.
    pools = {}
    for label, path in sources.items():
        documents = set()
        for text in iter_documents(path):
            content = normalize_document(text)
            if content and identify_language(content)[0] == "en":
                documents.add(content)
        pools[label] = documents

    # Discard conflicting labels and keep exact duplicates out of validation.
    overlap = pools["wiki"] & pools["cc"]
    for documents in pools.values():
        documents.difference_update(overlap)
    size = min(len(documents) for documents in pools.values())
    if size < 2:
        raise ValueError("Need at least two distinct English documents per source after deduplication.")

    rng = Random(336)
    n_valid = max(1, round(size * 0.1))
    train, valid = [], []
    for label, documents in pools.items():
        sample = rng.sample(sorted(documents), size)
        valid.extend(format_example(text, label) for text in sample[:n_valid])
        train.extend(format_example(text, label) for text in sample[n_valid:])

    for path, examples in ((TRAIN_PATH, train), (VALID_PATH, valid)):
        rng.shuffle(examples)
        with path.open("w", encoding="utf-8") as output:
            for example in examples:
                output.write(example + "\n")
        print(f"{path.name}: {len(examples)} documents ({len(examples) // 2} per class)")


def train_quality_model() -> None:
    """Train a binary source classifier and report held-out source accuracy."""
    model = fasttext.train_supervised(
        input=str(TRAIN_PATH), wordNgrams=1, lr=0.5, dim=50, epoch=25, thread=1
    )
    count, precision, recall = model.test(str(VALID_PATH))
    print(f"Validation n={count}, precision@1={precision:.3f}, recall@1={recall:.3f}")
    model.save_model(str(MODEL_PATH))


if __name__ == "__main__":
    prepare_data()
    train_quality_model()
