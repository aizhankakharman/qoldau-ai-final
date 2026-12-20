"""PII scrubbing and Kazakh script detection for raw complaint texts.

Used by the local labeling tool to pre-fill `text_clean` before human review.
Standard library only; no network or model calls.
"""

import re

KAZAKH_CHARS = frozenset("әіңғүұқөһӘІҢҒҮҰҚӨҺ")
_KAZAKH_RE = re.compile(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]")

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])"
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9._%+\-])"
)

# Kazakhstan phone formats: +7 7xx xxx xx xx, 87xxxxxxxxx, with spaces,
# dashes, or brackets around the operator / city code.
_SEP = r"[ \t]?-?[ \t]?"
_PHONE_RE = re.compile(
    r"(?<![\w+])"
    r"(?:\+7|8)"
    r"[ \t\-]?"
    r"(?:"
    rf"\([ \t]*7\d{{2}}[ \t]*\)(?:{_SEP}\d){{7}}"
    r"|"
    rf"\[[ \t]*7\d{{2}}[ \t]*\](?:{_SEP}\d){{7}}"
    r"|"
    rf"\([ \t]*7\d{{3}}[ \t]*\)(?:{_SEP}\d){{6}}"
    r"|"
    rf"\[[ \t]*7\d{{3}}[ \t]*\](?:{_SEP}\d){{6}}"
    r"|"
    rf"7(?:{_SEP}\d){{9}}"
    r")"
    r"(?![\-\d])"
)

# Order, tracking, or card numbers: 6+ digits in a contiguous run, optionally
# separated into space-delimited groups (or 4-digit hyphenated card groups).
# Excludes dot-separated dates like 12.12 or 12.12.2025.
_CARD_HYPHEN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{4}(?:-\d{4}){2,3}(?!\d)(?!\.\d)")
_DIGIT_GROUPS_RE = re.compile(r"(?<!\d)(?<!\d\.)\d+(?:[ \t]+\d+)*(?!\d)(?!\.\d)")


def has_kazakh_letters(text: str) -> bool:
    """Return True if text contains any Kazakh-specific Cyrillic letter."""
    if not text:
        return False
    return bool(_KAZAKH_RE.search(text))


def scrub(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace emails, Kazakhstan phone numbers, and 6+ digit numbers.

    Returns (clean_text, replacements) where replacements is a list of
    (original_substring, replacement_token) tuples in left-to-right order.
    """
    if not text:
        return "", []

    masked = text
    spans: list[tuple[int, int, str, str]] = []

    def _mask_matches(pattern: re.Pattern[str], token: str, min_digits: int = 0) -> None:
        nonlocal masked
        chars = list(masked)
        changed = False
        for m in pattern.finditer(masked):
            s, e = m.start(), m.end()
            orig = text[s:e]
            if min_digits and sum(ch.isdigit() for ch in orig) < min_digits:
                continue
            spans.append((s, e, orig, token))
            for idx in range(s, e):
                chars[idx] = "\x00"
            changed = True
        if changed:
            masked = "".join(chars)

    _mask_matches(_EMAIL_RE, "[EMAIL]")
    _mask_matches(_PHONE_RE, "[PHONE]")
    _mask_matches(_CARD_HYPHEN_RE, "[ORDER]", min_digits=6)
    _mask_matches(_DIGIT_GROUPS_RE, "[ORDER]", min_digits=6)

    if not spans:
        return text, []

    spans.sort(key=lambda item: item[0])
    out: list[str] = []
    replacements: list[tuple[str, str]] = []
    cursor = 0
    for s, e, orig, token in spans:
        out.append(text[cursor:s])
        out.append(token)
        replacements.append((orig, token))
        cursor = e
    out.append(text[cursor:])
    return "".join(out), replacements
