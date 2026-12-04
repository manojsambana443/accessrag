"""PII redaction applied to every chunk before it is embedded or stored.

Redacting before embedding matters: once a phone number is inside an embedding and in the
chunk text, any user with access to that chunk can get it back out through a question.
Regexes cover the identifiers that show up in Indian and US HR / finance documents. Card
numbers are only redacted when they pass the Luhn check, to avoid eating order numbers.
"""

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b")),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("PHONE", re.compile(r"(?<![\w])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}\b"           # India
                         r"|(?<![\w])\+1[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b")),  # US
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def redact(text: str) -> tuple[str, int]:
    """Return (redacted_text, number_of_redactions)."""
    count = 0

    def card_sub(m: re.Match[str]) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            count += 1
            return "[REDACTED_CARD]"
        return m.group(0)

    text = _CARD.sub(card_sub, text)
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(f"[REDACTED_{label}]", text)
        count += n
    return text, count
