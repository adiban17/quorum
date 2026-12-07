"""Read PDF pages and their text: the per-page features every splitter works from."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

TOP_LINES = 12
BOTTOM_LINES = 3
MAX_FONT_TEXT = 200
FONT_TOLERANCE = 0.5  # spans within this many points of the largest size count as "largest"
MAX_FOOTER_NUMBER = 9999

# "12", "Page 12", "page 12 of 40", "- 12 -", "-12-"
_FOOTER = re.compile(r"^(?:page\s+)?-?\s*(\d{1,4})\s*-?(?:\s+of\s+\d{1,4})?$", re.IGNORECASE)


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
    footer_page_number: int | None = None


def parse_footer_number(lines: list[str]) -> int | None:
    """The printed page number in the bottom lines (checked from the last line up), else None."""
    for line in reversed(lines):
        match = _FOOTER.match(line.strip())
        if match:
            number = int(match.group(1))
            if 1 <= number <= MAX_FOOTER_NUMBER:
                return number
    return None


def _lines_and_spans(page_dict: dict[str, Any]) -> tuple[list[str], list[tuple[float, str]]]:
    """Text lines in block order (non-empty, stripped) and every non-blank (size, text) span."""
    lines: list[str] = []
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
                lines.append(joined)
    return lines, spans


def page_features_from_dict(index: int, page_dict: dict[str, Any]) -> PageFeatures:
    """Build PageFeatures from a page.get_text("dict") result. A blank page gives empty defaults."""
    lines, spans = _lines_and_spans(page_dict)
    text = "\n".join(lines)
    compact = re.sub(r"\s+", "", text)
    char_count = len(compact)
    digits = sum(ch.isdigit() for ch in compact)
    largest = max((size for size, _ in spans), default=0.0)
    largest_text = " ".join(t for size, t in spans if size >= largest - FONT_TOLERANCE) if spans else ""
    bottom = lines[-BOTTOM_LINES:]
    return PageFeatures(
        index=index,
        text=text,
        top_lines=lines[:TOP_LINES],
        bottom_lines=bottom,
        largest_font_size=round(largest, 2),
        largest_font_text=largest_text[:MAX_FONT_TEXT],
        char_count=char_count,
        digit_ratio=digits / char_count if char_count else 0.0,
        footer_page_number=parse_footer_number(bottom),
    )


def extract_page_features(pdf_path: Path) -> list[PageFeatures]:
    """PageFeatures for every page of the PDF, in order (one get_text("dict") pass per page)."""
    with pymupdf.open(pdf_path) as doc:
        return [page_features_from_dict(i, page.get_text("dict")) for i, page in enumerate(doc)]
