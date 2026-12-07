"""Read PDF pages and their text: the per-page features every splitter works from."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import pymupdf

TOP_LINES = 12
BOTTOM_LINES = 3
MAX_FONT_TEXT = 200
FONT_TOLERANCE = 0.5  # spans within this many points of the largest size count as "largest"
MAX_PAGE_NUMBER = 9999  # "Page N" forms
MAX_SHORT_NUMBER = 999  # bare numbers, section numbers and short footer text, so a bare year never counts
MAX_FOOTER_TEXT = 40  # a footer line with words is at most this long
SAME_ROW = 2.0  # points: lines whose tops are this close sit on the lowest row together

_PAGE = re.compile(r"^page\s+(?:([a-z]{1,2})\s*-\s*)?(\d{1,4})(?:\s+of\s+\d{1,4})?$", re.IGNORECASE)
_SECTION = re.compile(r"^([a-z]{1,2})\s*-\s*(\d{1,3})$", re.IGNORECASE)  # F-12, A-3, S-1, F - 12
_BARE = re.compile(r"^-?\s*(\d{1,3})\s*-?$")  # 12, - 12 -, -12-
_SMALL_INT = re.compile(r"^\d{1,3}$")
_NUMERIC = re.compile(r"^[\d,.$()%]+$")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_LETTER = re.compile(r"[a-z]", re.IGNORECASE)


class Footer(NamedTuple):
    prefix: str | None  # "F" for F-12; None for plain page numbers
    number: int


@dataclass
class PageFeatures:
    index: int  # 0-based page number in the PDF
    text: str = ""
    top_lines: list[str] = field(default_factory=list)  # first TOP_LINES non-empty lines
    bottom_lines: list[str] = field(default_factory=list)  # last BOTTOM_LINES non-empty lines
    largest_font_size: float = 0.0
    largest_font_text: str = ""
    char_count: int = 0  # non-whitespace characters
    digit_ratio: float = 0.0  # digits / char_count
    footer_page_number: int | None = None  # see footer_number
    footer_prefix: str | None = None  # section letters of the footer number ("F" for F-12)


def _short_text_number(line: str) -> int | None:
    """A short line with words that ends or starts with an integer 1-999 ("2025 FORM 10-K 28",
    "51 MASTERCARD 2024 FORM 10-K"). Any other purely numeric token must be a year, else it is a table row."""
    if len(line) > MAX_FOOTER_TEXT or not _LETTER.search(line):
        return None
    tokens = line.split()
    for position in (len(tokens) - 1, 0):
        if not _SMALL_INT.match(tokens[position]):
            continue
        others = [t for i, t in enumerate(tokens) if i != position]
        if any(_NUMERIC.match(t) and not _YEAR.match(t) for t in others):
            return None
        number = int(tokens[position])
        return number if 1 <= number <= MAX_SHORT_NUMBER else None
    return None


def parse_footer(line: str) -> Footer | None:
    """The page number printed on one footer line, else None. Forms: "Page 12", "Page 12 of 40" (1-9999),
    "Page F-12", "F-12" / "F - 12" (section prefix), a bare "12" or "- 12 -" (1-999), or short text that
    ends or starts with the number."""
    text = " ".join(line.split())
    if not text:
        return None
    for pattern, limit in ((_PAGE, MAX_PAGE_NUMBER), (_SECTION, MAX_SHORT_NUMBER)):
        match = pattern.match(text)
        if match:
            prefix = match.group(1).upper() if match.group(1) else None
            number = int(match.group(2))
            limit = MAX_SHORT_NUMBER if prefix else limit
            return Footer(prefix, number) if 1 <= number <= limit else None
    match = _BARE.match(text)
    if match:
        number = int(match.group(1))
        return Footer(None, number) if 1 <= number <= MAX_SHORT_NUMBER else None
    number = _short_text_number(text)
    return Footer(None, number) if number is not None else None


def parse_footer_number(lines: list[str]) -> Footer | None:
    """The first footer found in lines, checked from the last one back."""
    for line in reversed(lines):
        footer = parse_footer(line)
        if footer is not None:
            return footer
    return None


def footer_step(prev: PageFeatures, cur: PageFeatures) -> str | None:
    """ "continues" (same section, cur == prev + 1) or "breaks" (same section, any other number); None when
    either footer is unknown or the sections differ (page 98 then F-1), so unknown is never a break."""
    if prev.footer_page_number is None or cur.footer_page_number is None:
        return None
    if prev.footer_prefix != cur.footer_prefix:
        return None
    return "continues" if cur.footer_page_number == prev.footer_page_number + 1 else "breaks"


@dataclass(frozen=True)
class _Line:
    text: str
    x0: float
    y0: float


def footer_number(lines: list[_Line]) -> Footer | None:
    """The page number on the lowest text row, wherever it sits: Chromium prints an HTML page's footer right
    after its content, not at the page bottom. Lines on that row are tried right to left."""
    if not lines:
        return None
    lowest = max(line.y0 for line in lines)
    row = sorted((line for line in lines if line.y0 >= lowest - SAME_ROW), key=lambda line: line.x0)
    return parse_footer_number([line.text for line in row])


def _lines_and_spans(page_dict: dict[str, Any]) -> tuple[list[_Line], list[tuple[float, str]]]:
    """Text lines in block order (non-empty, stripped, positioned) and every non-blank (size, text) span."""
    lines: list[_Line] = []
    spans: list[tuple[float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # 0 = text; images and drawings carry no text
            continue
        for line in block.get("lines", []):
            parts = []
            for span in line.get("spans", []):
                text = span.get("text", "")
                parts.append(text)
                if text.strip():
                    spans.append((float(span.get("size", 0.0)), text.strip()))
            joined = "".join(parts).strip()
            if joined:
                x0, y0 = line.get("bbox", (0.0, 0.0, 0.0, 0.0))[:2]
                lines.append(_Line(joined, float(x0), float(y0)))
    return lines, spans


def page_features_from_dict(index: int, page_dict: dict[str, Any]) -> PageFeatures:
    """Build PageFeatures from a page.get_text("dict") result. A blank page gives empty defaults."""
    positioned, spans = _lines_and_spans(page_dict)
    lines = [line.text for line in positioned]
    text = "\n".join(lines)
    compact = re.sub(r"\s+", "", text)
    char_count = len(compact)
    digits = sum(ch.isdigit() for ch in compact)
    largest = max((size for size, _ in spans), default=0.0)
    largest_text = " ".join(t for size, t in spans if size >= largest - FONT_TOLERANCE) if spans else ""
    bottom = lines[-BOTTOM_LINES:]
    footer = footer_number(positioned)
    return PageFeatures(
        index=index,
        text=text,
        top_lines=lines[:TOP_LINES],
        bottom_lines=bottom,
        largest_font_size=round(largest, 2),
        largest_font_text=largest_text[:MAX_FONT_TEXT],
        char_count=char_count,
        digit_ratio=digits / char_count if char_count else 0.0,
        footer_page_number=footer.number if footer else None,
        footer_prefix=footer.prefix if footer else None,
    )


def extract_page_features(pdf_path: Path) -> list[PageFeatures]:
    """PageFeatures for every page of the PDF, in order (one get_text("dict") pass per page)."""
    with pymupdf.open(pdf_path) as doc:
        return [page_features_from_dict(i, page.get_text("dict")) for i, page in enumerate(doc)]
