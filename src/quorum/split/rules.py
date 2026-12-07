"""Rule-based packet splitter: a page starts a document when it carries a start cue and no veto."""

from __future__ import annotations

import re
from collections.abc import Sequence

from quorum.pdfutils.pages import PageFeatures, footer_step
from quorum.split.base import normalise_starts

HEADER_LINES = 3  # exhibit headers and signature titles must be this close to the top
COVER_LINES = 15
BLANK_CHARS = 30  # fewer non-whitespace characters than this = blank page

POSITIVE_SIGNALS = ("exhibit_header", "cover_page", "press_release", "certification", "page_reset")
NEGATIVE_SIGNALS = ("exhibit_index", "blank", "intentionally_blank", "signature_page")
SIGNAL_NAMES = POSITIVE_SIGNALS + NEGATIVE_SIGNALS

_EXHIBIT = re.compile(r"^EXHIBIT\s+\d+(\.\d+)?[A-Z]?\b(?!\s*INDEX)", re.IGNORECASE)
_EXHIBIT_INDEX = re.compile(r"EXHIBIT\s+INDEX|INDEX\s+TO\s+EXHIBITS", re.IGNORECASE)
_SEC = re.compile(r"SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION", re.IGNORECASE)
_FORM = re.compile(r"\bFORM\s+(10-K|10-Q|8-K)\b", re.IGNORECASE)
_IMMEDIATE = re.compile(r"FOR\s+IMMEDIATE\s+RELEASE", re.IGNORECASE)
_REPORTS = re.compile(r"\breports\b", re.IGNORECASE)
_QUARTER_RESULTS = re.compile(r"\b(quarter|results)\b", re.IGNORECASE)
_CERTIFICATION = re.compile(r"CERTIFICATION\s+(PURSUANT\s+TO|OF)\b", re.IGNORECASE)
_LEFT_BLANK = re.compile(r"intentionally\s+left\s+blank", re.IGNORECASE)
_SIGNATURES = re.compile(r"^SIGNATURES?\.?$", re.IGNORECASE)


def _first_lines(page: PageFeatures, count: int) -> list[str]:
    if count <= len(page.top_lines):
        return page.top_lines[:count]
    return [line for line in (raw.strip() for raw in page.text.splitlines()) if line][:count]


def page_signals(page: PageFeatures, prev: PageFeatures | None = None) -> dict[str, bool]:
    """Every rules signal of a page, in SIGNAL_NAMES order. prev is needed for page_reset."""
    header = page.top_lines[:HEADER_LINES]
    cover = _first_lines(page, COVER_LINES)
    top_text = "\n".join(page.top_lines)
    return {
        "exhibit_header": any(_EXHIBIT.match(line) for line in header),
        "cover_page": any(_SEC.search(line) for line in cover) and any(_FORM.search(line) for line in cover),
        "press_release": bool(_IMMEDIATE.search(top_text))
        or any(_REPORTS.search(line) and _QUARTER_RESULTS.search(line) for line in page.top_lines),
        "certification": bool(_CERTIFICATION.search(top_text)),
        # Both numbers known, same section (page 98 then F-1 is not a reset), back to 1 after a higher number.
        "page_reset": (
            prev is not None
            and footer_step(prev, page) == "breaks"
            and page.footer_page_number == 1
            and (prev.footer_page_number or 0) > 1
        ),
        "exhibit_index": bool(_EXHIBIT_INDEX.search(top_text)),
        "blank": page.char_count < BLANK_CHARS,
        "intentionally_blank": bool(_LEFT_BLANK.search(page.text)),
        "signature_page": any(_SIGNATURES.match(line) for line in header),
    }


def is_start(signals: dict[str, bool]) -> bool:
    """A start cue and no veto."""
    return any(signals[name] for name in POSITIVE_SIGNALS) and not any(
        signals[name] for name in NEGATIVE_SIGNALS
    )


class RulesSplitter:
    method = "rules"

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        starts = [i for i in range(1, len(pages)) if is_start(page_signals(pages[i], pages[i - 1]))]
        return normalise_starts(starts, len(pages))
