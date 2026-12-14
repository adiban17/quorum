"""Normalize printed values: numbers and signs, units and scale, long dates and row labels."""

from __future__ import annotations

import calendar
import re
from datetime import date
from decimal import Decimal, InvalidOperation

DASHES = frozenset({"-", "‐", "‑", "‒", "–", "—", "―", "−"})
MINUS_SIGNS = ("-", "−", "–")
# Footnote markers: a single letter in parentheses, or a symbol. A digit in parentheses is a negative number.
FOOTNOTE_RE = re.compile(r"\(\s*[A-Za-z]\s*\)|[*†‡§]")
_NUMBER_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")

UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "thousands": Decimal(1000),
    "millions": Decimal(10**6),
    "billions": Decimal(10**9),
}
_UNIT_RE = re.compile(
    r"\bin\s+(thousands|millions|billions)\b"
    r"|\b(thousands|millions|billions)\s+of\s+(?:u\.?\s?s\.?\s+)?dollars\b"
    r"|\(\s*(thousands|millions|billions)\b(?=\s*(?:\)|,|;|except\b))",
    re.IGNORECASE,
)
# A units line or parenthetical that starts with the unit word: "(Millions)", "(MILLIONS, EXCEPT PER SHARE DATA)",
# "millions except per-share amounts", "Millions of dollars". Only short lines, so prose ("millions of
# customers ...") does not count.
_UNIT_LINE_RE = re.compile(
    r"^\(?\s*(thousands|millions|billions)\b\s*(?:$|[,);]|except\b|of\s+(?:u\.?\s?s\.?\s+)?dollars\b)",
    re.IGNORECASE,
)
UNIT_LINE_MAX_CHARS = 60

MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
LONG_DATE_PATTERN = rf"{MONTH_PATTERN}\s+\d{{1,2}}\s*,\s*\d{{4}}"
_DATE_RE = re.compile(rf"\b({MONTH_PATTERN})\s+(\d{{1,2}})\s*,\s*(\d{{4}})\b", re.IGNORECASE)
_MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_abbr) if name}
_MONTHS["sept"] = 9

_DOT_LEADER_RE = re.compile(r"(?:\s*\.){2,}\s*$")


def parse_number(raw: str | None) -> Decimal | None:
    """A printed number as a Decimal: "(1,234)" -> -1234, "$ 6.08" -> 6.08.

    $, commas, whitespace and footnote markers ((a), *, daggers) are ignored. Parentheses or a leading minus mean
    negative. A lone dash, an empty string or anything that is not a number gives None.
    """
    if raw is None:
        return None
    text = re.sub(r"\s+", "", FOOTNOTE_RE.sub("", raw)).replace("$", "")
    if not text or text in DASHES:
        return None
    negative = False
    if text.startswith("(") or text.endswith(")"):
        negative = True
        text = text.strip("()").replace("$", "")
    if text.startswith(MINUS_SIGNS) and len(text) > 1:
        negative = not negative
        text = text[1:]
    if not text or text in DASHES or not _NUMBER_RE.fullmatch(text):
        return None
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    return -value if negative else value


def find_multiplier(text: str | None) -> Decimal | None:
    """The scale stated in a text ("in millions", "($ in thousands)", "millions of dollars", or a short line
    starting with the unit word such as "(Millions, except per share amounts)"), else None."""
    if not text:
        return None
    match = _UNIT_RE.search(text)
    if match is not None:
        return UNIT_MULTIPLIERS[(match.group(1) or match.group(2) or match.group(3)).lower()]
    for line in text.splitlines():
        line = " ".join(line.split())
        if len(line) <= UNIT_LINE_MAX_CHARS and (line_match := _UNIT_LINE_RE.match(line)):
            return UNIT_MULTIPLIERS[line_match.group(1).lower()]
    return None


def page_multiplier(page_text: str | None, previous_text: str | None) -> tuple[Decimal, bool]:
    """(multiplier, found): the page's units, else the previous page's, else (1, False)."""
    for text in (page_text, previous_text):
        found = find_multiplier(text)
        if found is not None:
            return found, True
    return Decimal(1), False


def scale(value: Decimal | None, multiplier: Decimal, per_share: bool) -> Decimal | None:
    """The full value: printed number x multiplier. Per-share values are never multiplied."""
    if value is None:
        return None
    return value if per_share else value * multiplier


def printed_amount(value: float, multiplier: Decimal, per_share: bool) -> str:
    """How a full value would be printed (absolute, with thousands commas): 391035000000 at 1e6 -> "391,035"."""
    if per_share:
        return f"{abs(value):.2f}"
    return f"{round(abs(Decimal(str(value))) / multiplier):,}"


def parse_long_date(text: str | None) -> date | None:
    """The first "Month D, YYYY" date in a text ("Sept. 28, 2024", "December 28,2024"), else None."""
    if not text:
        return None
    match = _DATE_RE.search(text)
    if match is None:
        return None
    month_word = match.group(1).rstrip(".").lower()
    month = _MONTHS.get(month_word[:4] if month_word.startswith("sept") else month_word[:3])
    if month is None:
        return None
    try:
        return date(int(match.group(3)), month, int(match.group(2)))
    except ValueError:
        return None


def normalize_label(label: str) -> str:
    """A row label for matching: lower-case, no footnotes, $, dot leaders or trailing colon, single spaces."""
    text = FOOTNOTE_RE.sub(" ", label.replace("’", "'").replace("$", " "))
    text = _DOT_LEADER_RE.sub("", text)
    text = " ".join(text.split()).lower()
    return text.rstrip(" :,").strip()
