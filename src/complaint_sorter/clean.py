"""normalise complaint text and handle the cfpb redaction placeholders

cfpb scrubs personal details before publishing: names and account numbers
become XXXX, dates become XX/XX/XXXX and dollar amounts are wrapped like {$250.00}
"""

from __future__ import annotations

import re

MODES = ("keep", "mask", "drop")

_AMOUNT = re.compile(r"\{\$[\d,]*(?:\.\d+)?\}")  # cfpb wraps every amount in braces
_DATE = re.compile(r"\b(?:XX|\d{1,2})/(?:XX|\d{1,2})/(?:XXXX|XX|\d{4}|\d{2})\b")  # full or partly redacted date
_REDACTED = re.compile(r"\bX{2,}\b|X{4,}")  # standalone XX or XXXX, or a run of 4+ glued to a word
_REPEAT_REDACTED = re.compile(r"(?:_redacted_\s*){2,}")  # XXXX XXXX becomes one token
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]{2,}")  # 2+ letters or digits in a row, like the tf-idf word block wants, underscores do not count
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def normalise(text: str) -> str:
    """straighten curly quotes and squash whitespace, nothing else"""
    if not isinstance(text, str):
        return ""  # nan or none from pandas
    return _SPACE.sub(" ", text.translate(_QUOTES)).strip()


def clean_text(text: str, mode: str = "mask") -> str:
    """apply one redaction mode to a narrative

    keep: leave XXXX in place so the model sees it as a word
    mask: turn amounts, dates and other XXXX into _amount_ _date_ _redacted_
    drop: remove the placeholders entirely
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    text = normalise(text)
    if mode == "keep":
        return text
    sub_amount, sub_date, sub_red = (" _amount_ ", " _date_ ", " _redacted_ ") if mode == "mask" else (" ", " ", " ")
    text = _AMOUNT.sub(sub_amount, text)  # amounts first so their digits are not read as a date
    text = _DATE.sub(sub_date, text)
    text = _REDACTED.sub(sub_red, text)
    if mode == "mask":
        text = _REPEAT_REDACTED.sub("_redacted_ ", text)
    return _SPACE.sub(" ", text).strip()


def redaction_share(text: str) -> float:
    """share of whitespace tokens that are XXXX style placeholders"""
    tokens = normalise(text).split()
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if "XX" in t) / len(tokens)  # catches XX/XX/XXXX too


def has_words(text: str) -> bool:
    """true if anything a model can read is left once the placeholders are dropped"""
    return bool(_WORD.search(clean_text(text, "drop")))  # drop leaves / . - @ from XXXX/XXXX and dates, those are not words
