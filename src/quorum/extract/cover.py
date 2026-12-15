"""Extract cover-page fields of a 10-K, 10-Q or 8-K: form type, period end and company name."""

from __future__ import annotations

import re

import pymupdf

from quorum.extract.normalize import LONG_DATE_PATTERN, parse_long_date
from quorum.extract.schema import CONF_EXACT, CONF_WEAK, ExtractedField

COVER_PAGES = 2
TENK = "10-K"
# FORM 10-K, 10-Q or 8-K; the trailing \b rejects transition reports (10-KT, 10-QT), "/A" amendments still count.
FORM_RE = re.compile(r"FORM\s+(10-K|10-Q|8-K)\b", re.IGNORECASE)
# Up to PERIOD_GAP characters may separate the phrase from its date: two-column covers interleave them
# ("For the fiscal year ended Commission file December 31, 2025").
PERIOD_GAP = 60
PERIOD_RE = re.compile(
    rf"for\s+the\s+(?:fiscal\s+)?year\s+ended\s+(?:.{{0,{PERIOD_GAP}}}?\b)?({LONG_DATE_PATTERN})", re.IGNORECASE
)
QUARTER_PERIOD_RE = re.compile(
    rf"for\s+the\s+(?:fiscal\s+)?(?:quarterly\s+period|quarter)\s+ended\s+(?:.{{0,{PERIOD_GAP}}}?\b)?"
    rf"({LONG_DATE_PATTERN})",
    re.IGNORECASE,
)
# The period phrase each form's cover prints; an 8-K cover has a report date, not a period, so it has none.
PERIOD_PATTERNS: dict[str, re.Pattern[str]] = {TENK: PERIOD_RE, "10-Q": QUARTER_PERIOD_RE}
REGISTRANT_RE = re.compile(r"exact\s+name\s+of\s+registrants?", re.IGNORECASE)
COMMISSION_FILE_RE = re.compile(r"commission\s+file", re.IGNORECASE)
# Fallback when a cover has no usable registrant line: the first short line ending in a corporate suffix.
COMPANY_SUFFIX_RE = re.compile(
    r"(?:\b(?:inc|incorporated|corp|corporation|company|co|ltd|limited|plc|llc|l\.p|holdings|group|bancorp)"
    r"|&\s*co)\.?$",
    re.IGNORECASE,
)
# Cover vocabulary that is never part of a registrant's name (two-column covers put these next to the name).
NOT_A_NAME_RE = re.compile(
    r"\b(?:exchange|act|section|commission|registrants?|notes?|stock|securities|shares?|due|filer|report|number|"
    r"file|identification|employer|telephone|address|incorporation|organization|jurisdiction|charters?|period|"
    r"transition|annual|irs|offices?|mark)\b|\d{4}",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(r"^an?\s", re.IGNORECASE)  # "An Illinois Corporation" is a state of incorporation
MAX_NAME_CHARS = 80
NAME_ABOVE_LINES = 4  # how far above the registrant line the name may sit
NAME_BELOW_LINES = 10  # ... and below it (label-then-value and table layouts)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _bbox(page: pymupdf.Page, needle: str) -> list[float] | None:
    hits = page.search_for(needle)
    if not hits:
        return None
    rect = hits[0]
    return [round(rect.x0, 2), round(rect.y0, 2), round(rect.x1, 2), round(rect.y1, 2)]


def form_type(text: str) -> str | None:
    """ "10-K", "10-Q" or "8-K" from the first FORM 10-K / 10-Q / 8-K in the text (not 10-KT / 10-QT), else None."""
    match = FORM_RE.search(_collapse(text))
    return match.group(1).upper() if match else None


def period_end_text(text: str, form: str = TENK) -> str | None:
    """The printed date after the form's period phrase: "for the (fiscal) year ended" (10-K), "for the (fiscal)
    quarterly period / quarter ended" (10-Q). None when absent, and always for a form without one (8-K)."""
    pattern = PERIOD_PATTERNS.get(form)
    match = pattern.search(_collapse(text)) if pattern is not None else None
    return match.group(1) if match else None


def plausible_name(line: str) -> str | None:
    """The line as a registrant name, or None: some letters, at most MAX_NAME_CHARS, not "a/an ..." and no cover
    vocabulary unless it ends in a corporate suffix."""
    name = _collapse(line).rstrip(" ,;:")
    if sum(c.isalpha() for c in name) < 2 or len(name) > MAX_NAME_CHARS or name.startswith("("):
        return None
    if ARTICLE_RE.search(name):
        return None
    if COMPANY_SUFFIX_RE.search(name):  # "Intercontinental Exchange, Inc." is a name despite "Exchange"
        return name
    return None if NOT_A_NAME_RE.search(name) else name


def company_name(text: str) -> str | None:
    """The registrant name next to "Exact name of registrant": the nearest plausible line above it (the classic
    cover), the next plausible line below when the marker ends with ":" (label-then-value covers), else the first
    plausible line below it (table covers)."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not REGISTRANT_RE.search(line):
            continue
        below = lines[index + 1 : index + 1 + NAME_BELOW_LINES]
        if line.strip().endswith(":"):
            return next((n for n in map(plausible_name, below[:3]) if n), None)
        above = reversed(lines[max(0, index - NAME_ABOVE_LINES) : index])
        return next((n for n in map(plausible_name, above) if n), None) or next(
            (n for n in map(plausible_name, below) if n), None
        )
    return None


def company_name_fallback(text: str) -> str | None:
    """Without a registrant line: the first plausible line right after "Commission file number" (within 3
    lines), else the first plausible line ending in a corporate suffix (Inc., Corporation, Company, & Co., ...)."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if COMMISSION_FILE_RE.search(line):
            name = next((n for n in map(plausible_name, lines[index + 1 : index + 4]) if n), None)
            if name:
                return name
    for line in lines:
        name = plausible_name(line)
        if name and COMPANY_SUFFIX_RE.search(name):
            return name
    return None


def extract_cover(
    pdf: pymupdf.Document, first_page: int, last_page: int, form: str = TENK
) -> dict[str, ExtractedField | None]:
    """form_type, period_end (raw_text ISO) and company_name from the first two pages of the range. form is the
    document's classified form and picks the period phrase (period_end_text). company_name comes from the line
    above "Exact name of registrant" (0.95), else from company_name_fallback (0.75)."""
    found: dict[str, ExtractedField | None] = {"company_name": None, "form_type": None, "period_end": None}
    pages = range(first_page, min(first_page + COVER_PAGES - 1, last_page) + 1)
    for page_no in pages:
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
        if found["period_end"] is None and (printed := period_end_text(text, form)) is not None:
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
    if found["company_name"] is None:
        for page_no in pages:
            page = pdf[page_no - 1]
            name = company_name_fallback(page.get_text())
            if name is not None:
                found["company_name"] = ExtractedField(
                    name="company_name", raw_text=name, page_no=page_no, bbox=_bbox(page, name), confidence=CONF_WEAK
                )
                break
    return found
