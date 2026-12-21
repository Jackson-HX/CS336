"""A4 §2.6(a) — Gopher quality filters (handout, p. 8)."""


def gopher_quality_filter(text: str) -> bool:
    """Return True only when the document passes all four rules."""
    words = text.split()
    word_count = len(words)
    if not 50 <= word_count <= 100_000:
        return False

    mean_word_len = sum(len(word) for word in words) / word_count
    if not 3 <= mean_word_len <= 10:
        return False

    lines = text.splitlines()
    ellipsis_count = sum(line.rstrip().endswith("...") for line in lines)
    if ellipsis_count / len(lines) > 0.30:
        return False

    # Mixed words such as "GPT4" count as containing a letter.
    alpha_count = sum(any(char.isalpha() for char in word) for word in words)
    return alpha_count / word_count >= 0.80
