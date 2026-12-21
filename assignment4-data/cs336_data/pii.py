"""Mask common PII formats and count new replacements."""

import re

_EMAIL = re.compile(
    r"[\w%+'-]+(?:\.[\w%+'-]+)*@(?:[\w-]+\.)+[A-Za-z]{2,}\b"
)
_PHONE = re.compile(
    r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)"
)
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_IP = re.compile(rf"(?<!\d\.)\b{_OCTET}(?:\.{_OCTET}){{3}}\b(?!\.\d)")


def mask_emails(text: str) -> tuple[str, int]:
    return _EMAIL.subn("|||EMAIL_ADDRESS|||", text)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    return _PHONE.subn("|||PHONE_NUMBER|||", text)


def mask_ips(text: str) -> tuple[str, int]:
    return _IP.subn("|||IP_ADDRESS|||", text)
