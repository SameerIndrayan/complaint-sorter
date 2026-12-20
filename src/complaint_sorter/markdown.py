"""small markdown and number formatting helpers shared by report.py and readme_tables.py"""

from __future__ import annotations

import re

NAMES = {"tfidf": "TF-IDF SVM", "bert": "small BERT"}  # how the findings report names the two models
QUOTE_CHARS = 320  # long enough to show why the queue is unclear, short enough to read seven in a row


def f3(x: float) -> str:
    """three decimals, the precision every table in the readme uses"""
    return f"{x:.3f}"


def pct(x: float, digits: int = 1) -> str:
    """share as a percent with a fixed number of decimals"""
    return f"{x * 100:.{digits}f}%"


def signed(x: float, digits: int = 3) -> str:
    """explicit plus sign so a gap reads as a gap"""
    return f"{x:+.{digits}f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    """plain github markdown table"""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def shorten(text: str, n: int = QUOTE_CHARS) -> str:
    """whitespace collapsed, cut at the last space before n chars with ... so no word is split"""
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= n:
        return flat
    cut = flat[:n]
    if " " in cut:
        cut = cut[:cut.rindex(" ")]  # back up to a whole word
    return cut.rstrip(" ,.;:") + " ..."


def md_escape(text: str) -> str:
    """backslash the characters markdown would read as formatting so a quote shows as typed"""
    return re.sub(r"([\\`*_\[\]<>|#])", r"\\\1", text)
