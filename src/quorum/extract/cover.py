"""Extract cover-page fields of a 10-K: form type, fiscal period end and company name."""

from __future__ import annotations

import re

import pymupdf

from quorum.extract.normalize import LONG_DATE_PATTERN, parse_long_date
from quorum.extract.schema import CONF_EXACT, ExtractedField

COVER_PAGES = 2
FORM_RE = re.compile(r"FORM\s+10-K\b", re.IGNORECASE)
PERIOD_RE = re.compile(rf"for\s+the\s+(?:fiscal\s+)?year\s+ended\s+({LONG_DATE_PATTERN})", re.IGNORECASE)
REGISTRANT_RE = re.compile(r"exact\s+name\s+of\s+registrant", re.IGNORECASE)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _bbox(page: pymupdf.Page, needle: str) -> list[float] | None:
    hits = page.search_for(needle)
    if not hits:
        return None
    rect = hits[0]
    return [round(rect.x0, 2), round(rect.y0, 2), round(rect.x1, 2), round(rect.y1, 2)]


def form_type(text: str) -> str | None:
    """ "10-K" when the text says FORM 10-K (not 10-KT), else None."""
    return "10-K" if FORM_RE.search(_collapse(text)) else None


def period_end_text(text: str) -> str | None:
    """The printed date after "for the (fiscal) year ended", else None."""
    match = PERIOD_RE.search(_collapse(text))
    return match.group(1) if match else None


def company_name(text: str) -> str | None:
    """The nearest non-empty line above the line containing "Exact name of registrant"."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if REGISTRANT_RE.search(line):
            for above in reversed(lines[:index]):
                if above.strip():
                    return _collapse(above)
            return None
    return None


def extract_cover(pdf: pymupdf.Document, first_page: int, last_page: int) -> dict[str, ExtractedField | None]:
    """form_type, period_end (raw_text ISO) and company_name from the first two pages of the range."""
    found: dict[str, ExtractedField | None] = {"company_name": None, "form_type": None, "period_end": None}
    for page_no in range(first_page, min(first_page + COVER_PAGES - 1, last_page) + 1):
        page = pdf[page_no - 1]
        text = page.get_text()
        if found["form_type"] is None and (form := form_type(text)) is not None:
            match = FORM_RE.search(text)
            found["form_type"] = ExtractedField(
                name="form_type",
                raw_text=form,
                page_no=page_no,
                bbox=_bbox(page, match.group(0)) if match else None,
                confidence=CONF_EXACT,
            )
        if found["period_end"] is None and (printed := period_end_text(text)) is not None:
            parsed = parse_long_date(printed)
            if parsed is not None:
                found["period_end"] = ExtractedField(
                    name="period_end",
                    raw_text=parsed.isoformat(),
                    page_no=page_no,
                    bbox=_bbox(page, printed),
                    confidence=CONF_EXACT,
                )
        if found["company_name"] is None and (name := company_name(text)) is not None:
            found["company_name"] = ExtractedField(
                name="company_name", raw_text=name, page_no=page_no, bbox=_bbox(page, name), confidence=CONF_EXACT
            )
    return found
