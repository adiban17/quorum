"""Rule-based packet splitter: a page starts a document when it carries a start cue and no veto."""

from __future__ import annotations

import re
from collections.abc import Sequence

from quorum.pdfutils.pages import PageFeatures, footer_step
from quorum.split.base import normalise_starts

HEADER_LINES = 3  # exhibit headers and signature titles must be this close to the top
LABEL_LOOKBACK = 3  # a page's label is compared with the most recent label on this many previous pages
COVER_LINES = 15
BLANK_CHARS = 30  # fewer non-whitespace characters than this = blank page

POSITIVE_SIGNALS = ("exhibit_label_changed", "cover_page", "press_release", "certification", "page_reset")
NEGATIVE_SIGNALS = ("exhibit_index", "blank", "intentionally_blank", "signature_page")
NEUTRAL_SIGNALS = ("exhibit_header", "exhibit_label_same")  # features only: neither a cue nor a veto
SIGNAL_NAMES = POSITIVE_SIGNALS + NEGATIVE_SIGNALS + NEUTRAL_SIGNALS

# "Exhibit 10.14.6", "EXHIBIT 21", "Exhibit 10.2A", "Exhibit 10(tt)", "Exhibit (10-22)", "EXHIBIT (21)", each
# followed by the end of the line, whitespace, ":", "-", em dash or en dash and then any title.
_LABEL = r"\d{1,3}(?:[.-]\d{1,3}){0,3}[A-Z]?(?:\([A-Z0-9]{1,4}\))?"
_EXHIBIT_LABEL = re.compile(
    rf"^EXHIBIT\s+(?:({_LABEL})|\(({_LABEL})\))(?=$|[\s:\-\u2014\u2013])", re.IGNORECASE
)
XBRL_EXHIBITS = frozenset({"101", "104"})  # interactive data / cover page: never a document start
_LEADING_NUMBER = re.compile(r"\d+")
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


def parse_exhibit_label(top_lines: Sequence[str]) -> str | None:
    """The exhibit label printed in the first HEADER_LINES lines, normalised, else None.

    Only a line that starts with "Exhibit <label>" counts, whatever its length, so a sentence such as
    "as described in Exhibit 10.3" never does; "Exhibit Index", "Exhibit No." and the like have no label.
    XBRL exhibits (101, 104 and any 101.x / 104.x) give no label, and the next line is tried. An exhibit index
    page (its top lines say "Exhibit Index" / "Index to Exhibits") gives no label: it lists them. Normalised:
    upper-cased, "-" read as "." ("10-22" and "10.22" are both "10.22"), outer parentheses dropped ("(21)" is
    "21"); "10(tt)" is "10(TT)"."""
    if any(_EXHIBIT_INDEX.search(line) for line in top_lines):
        return None  # an exhibit index lists labels; it is no exhibit's header
    for line in top_lines[:HEADER_LINES]:
        match = _EXHIBIT_LABEL.match(" ".join(line.split()))
        if not match:
            continue
        label = (match.group(1) or match.group(2)).upper().replace("-", ".")
        if _LEADING_NUMBER.match(label).group() in XBRL_EXHIBITS:  # type: ignore[union-attr]
            continue
        return label
    return None


PREV_PAGE_LABEL = object()  # page_signals default: the previous page's own label


def recent_labels(pages: Sequence[PageFeatures]) -> list[str | None]:
    """For each page, the most recent exhibit label on the LABEL_LOOKBACK pages before it (None if none), so
    one unlabelled page inside a running-header exhibit does not make the next labelled page look new."""
    labels = [parse_exhibit_label(page.top_lines) for page in pages]
    result: list[str | None] = []
    for i in range(len(pages)):
        window = labels[max(0, i - LABEL_LOOKBACK) : i]
        result.append(next((label for label in reversed(window) if label), None))
    return result


def page_signals(
    page: PageFeatures, prev: PageFeatures | None = None, prev_label: str | None | object = PREV_PAGE_LABEL
) -> dict[str, bool]:
    """Every rules signal of a page, keyed as SIGNAL_NAMES. prev is needed for page_reset. prev_label is the
    label to compare with (recent_labels); by default the previous page's own label."""
    header = page.top_lines[:HEADER_LINES]
    label = parse_exhibit_label(page.top_lines)
    if prev_label is PREV_PAGE_LABEL:
        prev_label = parse_exhibit_label(prev.top_lines) if prev is not None else None
    cover = _first_lines(page, COVER_LINES)
    top_text = "\n".join(page.top_lines)
    signals = {
        # A label that differs from the recent one: a running header ("Exhibit 19" on every page) is no cue.
        "exhibit_label_changed": label is not None and label != prev_label,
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
        "exhibit_header": label is not None,
        "exhibit_label_same": label is not None and label == prev_label,
    }
    return {name: signals[name] for name in SIGNAL_NAMES}


def is_start(signals: dict[str, bool]) -> bool:
    """A start cue and no veto."""
    return any(signals[name] for name in POSITIVE_SIGNALS) and not any(
        signals[name] for name in NEGATIVE_SIGNALS
    )


class RulesSplitter:
    method = "rules"

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        labels = recent_labels(pages)
        starts = [
            i for i in range(1, len(pages)) if is_start(page_signals(pages[i], pages[i - 1], labels[i]))
        ]
        return normalise_starts(starts, len(pages))
