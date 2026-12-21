"""A4 §2.2 — HTML to text conversion."""

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    """Extract plain text from the raw HTML body of a web page."""
    # TODO: Decode the HTML bytes as UTF-8.
    # TODO: If UTF-8 decoding fails, detect the encoding and retry.
    # TODO: Extract and return plain text using Resiliparse.
    try:
        decoded = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        method = detect_encoding(html_bytes)
        decoded = html_bytes.decode(method)

    return extract_plain_text(decoded)
