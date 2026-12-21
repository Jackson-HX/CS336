"""Temporary §3 reference. Replace these two functions during the rewrite."""
from collections import Counter, defaultdict
from hashlib import blake2b
from itertools import combinations
from pathlib import Path
import random
import unicodedata

import mmh3
from xopen import xopen


def exact_line_deduplication(input_files, output_directory):
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)

    def key(line):
        return blake2b(line.rstrip("\r\n").encode(), digest_size=16).digest()

    counts = Counter()
    for path in input_files:
        with xopen(path, "rt") as src:
            counts.update(key(line) for line in src)
    for path in input_files:
        with xopen(path, "rt") as src, xopen(out / Path(path).name, "wt") as dst:
            dst.writelines(line for line in src if counts[key(line)] == 1)


def shingles(text, n):
    text = unicodedata.normalize("NFD", text.lower())
    words = "".join(c for c in text if not unicodedata.category(c).startswith(("P", "M"))).split()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}


def minhash_deduplication(input_files, num_hashes, num_bands, ngrams, jaccard_threshold, output_directory):
    if min(num_hashes, num_bands, ngrams) < 1 or num_hashes % num_bands:
        raise ValueError("Use positive sizes and evenly sized bands")
    width = num_hashes // num_bands
    buckets = defaultdict(list)
    grams = []
    for i, path in enumerate(input_files):
        with xopen(path, "rt") as src:
            doc = shingles(src.read(), ngrams)
        grams.append(doc)
        signature = [min(mmh3.hash(g, seed, signed=False) for g in doc) for seed in range(num_hashes)]
        for start in range(0, num_hashes, width):
            buckets[start, tuple(signature[start:start+width])].append(i)

    parent = list(range(len(grams)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for group in buckets.values():
        for i, j in combinations(group, 2):
            if root(i) == root(j):
                continue
            a, b = grams[i], grams[j]
            if len(a & b) / len(a | b) > jaccard_threshold:
                parent[root(j)] = root(i)

    clusters = defaultdict(list)
    for i, path in enumerate(input_files):
        clusters[root(i)].append(Path(path))
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(336)
    for group in clusters.values():
        path = rng.choice(group)
        (out / path.name).write_bytes(path.read_bytes())
