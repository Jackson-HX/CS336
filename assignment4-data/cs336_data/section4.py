"""§4 local starter. Run from assignment4-data with python -m cs336_data.section4."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import tiktoken
from fastwarc.warc import ArchiveIterator, WarcRecordType

from .gopher import gopher_quality_filter
from .langid import identify_language
from .pii import mask_emails, mask_ips, mask_phone_numbers
from .quality import classify_quality
from .toxicity import classify_nsfw, classify_toxic_speech

DATA = Path(__file__).resolve().parents[1] / "data" / "pilot"


def student_filter(text: str) -> str | None:
    """Return the FIRST rejection reason, or None to keep the English page."""
    if not gopher_quality_filter(text):
        return "gopher"

    label, conf = classify_quality(text)
    if label == "cc" and conf > 0.8:
        return "quality"

    label, conf = classify_nsfw(text)
    if label == "nsfw" and conf > 0.9:
        return "nsfw"

    label, conf = classify_toxic_speech(text)
    if label == "toxic" and conf > 0.9:
        return "toxic"

    return None


def wet_documents(path):
    with path.open("rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.conversion):
            host = urlsplit(record.headers.get("WARC-Target-URI") or "").hostname
            text = record.reader.read().decode("utf-8", errors="replace").strip()
            if host and text:
                yield host, text


def encode_document(text, tokenizer):
    # Starter adapted from p.15: GPT-2 IDs followed by one end-of-document ID.
    return tokenizer.encode_ordinary(text) + [tokenizer.eot_token]


def prepare(source, student=False):
    start = perf_counter()
    output = DATA / ("student" if student else "baseline")
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen = set()
    samples = {"kept": [], "discarded": []}
    rng = Random(336)
    tokenizer = tiktoken.get_encoding("gpt2")
    with (output / "train.tmp").open("wb") as train, (output / "valid.tmp").open("wb") as valid:
        for host, text in wet_documents(source):
            counts["input"] += 1
            lang, score = identify_language(text)
            if lang != "en" or score < 0.7:
                counts["language"] += 1
                continue
            for mask in (mask_emails, mask_phone_numbers, mask_ips):
                text, _ = mask(text)
            fingerprint = sha256(" ".join(text.split()).encode()).digest()
            if fingerprint in seen:
                counts["duplicate"] += 1
                continue
            seen.add(fingerprint)
            # Hold out hosts BEFORE applying experimental filters.
            if int.from_bytes(sha256(host.encode()).digest()[:4], "big") % 10 == 0:
                counts["validation"] += 1
                dest = valid
            else:
                reason = student_filter(text) if student else None
                key = "discarded" if reason else "kept"
                samples[key].append(f"[{reason or key}] {text[:500]}")
                if reason:
                    counts[reason] += 1
                    continue
                counts["kept"] += 1
                dest = train
            np.asarray(encode_document(text, tokenizer), dtype=np.uint16).tofile(dest)

    print("Document counts by outcome:", dict(counts))
    for key, pool in samples.items():
        examples = rng.sample(pool, min(5, len(pool)))
        (output / f"{key}.txt").write_text("\n\n".join(examples), encoding="utf-8")
    for name in ("train", "valid"):
        n = (output / f"{name}.tmp").stat().st_size // 2
        print(f"{name}: {n:,} tokens")
        if n <= 256:
            raise ValueError(f"Insufficient {name} data. Check filters and source.")
    for name in ("train", "valid"):
        (output / f"{name}.tmp").replace(output / f"{name}.bin")
    print(f"{perf_counter()-start:.1f}s, output: {output}")
    # TODO 4: Compare kept.txt and discarded.txt. Report per-filter retention.
    # TODO 5 (full scale): adapt p.13's process pool across separate WET shards.
    # Keep model memory per worker in mind and deduplicate across shards.


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DATA / "sample.warc.wet.gz")
    parser.add_argument("--student", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.student)
