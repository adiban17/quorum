"""Rule-based extraction of the six numeric fields from a 10-K's statement pages."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import pymupdf
import yaml
from rapidfuzz import fuzz

from quorum.config import ConfigError
from quorum.db.status import ExtractionMethod, Statement
from quorum.extract.normalize import normalize_label, page_multiplier, parse_number, scale
from quorum.extract.schema import (
    CONF_EXACT,
    CONF_WEAK,
    FIELD_STATEMENT,
    NUMERIC_FIELDS,
    PER_SHARE_FIELDS,
    ExtractedField,
)
from quorum.extract.tables import LINE_TOLERANCE, Cell, ParsedTable, TableRow, read_table

logger = logging.getLogger(__name__)

FUZZY_MIN = 90  # rapidfuzz.fuzz.ratio (0-100) on lower-cased labels
PREFIX_MARK = "*"
SKIP_LABEL_RE = re.compile(r"non-?controlling", re.IGNORECASE)
PER_SHARE_RE = re.compile(r"per\s+(?:common\s+)?share", re.IGNORECASE)
TWO_DECIMALS_RE = re.compile(r"\d\.\d{2}(?!\d)")
# A diluted EPS row whatever its wording ("- Diluted", "Assuming dilution", "Basic and diluted", "...—diluted");
# "dilutive" (the effect of dilutive securities) is not one.
DILUTED_RE = re.compile(r"\bdilut(?:ed|ion)\b", re.IGNORECASE)
TRAILING_PAREN_RE = re.compile(r"\s*\([^()]*\)\s*$")  # "(Note 7)", "(Notes 1 and 2)", "(includes restricted cash)"
LIABILITIES_RE = re.compile(r"^liabilities\b", re.IGNORECASE)
DISCONTINUED_RE = re.compile(r"\bdiscontinued\b", re.IGNORECASE)
CONTINUING_RE = re.compile(r"\bcontinuing\s+operations\b", re.IGNORECASE)
EXACT, FUZZY = 0, 1


@dataclass(frozen=True)
class LabelEntry:
    text: str  # normalized
    prefix: bool
    exclude: bool = False  # a label this field must never take ("net income attributable to common *")

    def matches(self, label: str) -> bool:
        return label == self.text or (self.prefix and label.startswith(self.text + " "))


@dataclass
class PageContext:
    """One page to read: its number (1-based in the PDF), text and the previous page's text (for units)."""

    page_no: int
    page: pymupdf.Page
    text: str
    previous_text: str | None
    _table: ParsedTable | None = field(default=None, repr=False)

    @property
    def table(self) -> ParsedTable:
        if self._table is None:
            self._table = read_table(self.page)
        return self._table


def load_row_labels(path: Path) -> dict[str, tuple[LabelEntry, ...]]:
    """Field -> label entries in priority order, from field_concepts.yaml's row_labels key."""
    return dict(_load_row_labels(path.resolve()))


@lru_cache(maxsize=4)
def _load_row_labels(path: Path) -> tuple[tuple[str, tuple[LabelEntry, ...]], ...]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read row labels {path}: {exc}") from exc
    section = data.get("row_labels") if isinstance(data, dict) else None
    if not isinstance(section, dict):
        raise ConfigError(f"{path} has no 'row_labels' mapping")
    out = []
    for name in NUMERIC_FIELDS:
        raw = section.get(name)
        labels = raw.get("labels") if isinstance(raw, dict) else None
        excludes = raw.get("exclude", []) if isinstance(raw, dict) else []
        if not isinstance(labels, list) or not labels or not isinstance(excludes, list):
            raise ConfigError(f"{path}: row_labels.{name} needs a non-empty labels list (and an optional exclude list)")
        entries = []
        for label, exclude in [*((x, False) for x in labels), *((x, True) for x in excludes)]:
            text = str(label).strip()
            prefix = text.endswith(PREFIX_MARK)
            entries.append(LabelEntry(normalize_label(text.rstrip(PREFIX_MARK)), prefix, exclude))
        out.append((name, tuple(entries)))
    return tuple(out)


def match_label(label: str, entries: Sequence[LabelEntry]) -> tuple[int, int] | None:
    """(tier, rank) for a normalized label: EXACT for an equal or prefix entry, else FUZZY for
    fuzz.ratio >= FUZZY_MIN against a plain entry; rank is the entry's position. None if nothing matches."""
    if not label:
        return None
    for rank, entry in enumerate(entries):
        if not entry.exclude and entry.matches(label):
            return EXACT, rank
    best: tuple[float, int] | None = None
    for rank, entry in enumerate(entries):
        if entry.prefix or entry.exclude:
            continue
        score = fuzz.ratio(label, entry.text)
        if score >= FUZZY_MIN and (best is None or score > best[0]):
            best = (score, rank)
    return (FUZZY, best[1]) if best else None


def label_variants(label: str) -> list[str]:
    """The label, then the label without each trailing parenthetical: "cash and cash equivalents (notes 1 and 2)"
    -> [..., "cash and cash equivalents"]."""
    variants = [label]
    while TRAILING_PAREN_RE.search(variants[-1]):
        shorter = TRAILING_PAREN_RE.sub("", variants[-1], count=1).strip()
        if not shorter or shorter == variants[-1]:
            break
        variants.append(shorter)
    return variants


def match_row_label(label: str, entries: Sequence[LabelEntry]) -> tuple[int, int] | None:
    """match_label on the label and its variants without trailing parentheticals; None if any variant is
    excluded."""
    variants = label_variants(label)
    if any(entry.exclude and entry.matches(v) for v in variants for entry in entries):
        return None
    for variant in variants:
        matched = match_label(variant, entries)
        if matched is not None:
            return matched
    return None


def choose_column(
    table: ParsedTable, period_year: int | None, years: Mapping[int, int] | None = None
) -> tuple[int, bool] | None:
    """(column, year_matched). The column headed with period_end's year; if years are printed but none is that
    year, the newest year's column; with no header years at all, the first numeric column. years overrides the
    table's own header years (a continuation page inherits its statement's)."""
    if not table.column_centres:
        return None
    years = table.column_years if years is None else years
    counts = table.column_counts

    def fullest(columns: list[int]) -> int:  # two columns under one year: the one holding the data
        return max(columns, key=lambda c: (counts[c] if c < len(counts) else 0, -c))

    if years:
        if period_year is not None:
            matching = [column for column, year in years.items() if year == period_year]
            if matching:
                return fullest(matching), True
        newest = max(years.values())
        return fullest([column for column, year in years.items() if year == newest]), False
    return 0, False


def _rounded(rect: Sequence[float]) -> list[float]:
    return [round(float(v), 2) for v in rect]


def locate_bbox(page: pymupdf.Page, row: TableRow, cell: Cell) -> list[float]:
    """page.search_for(raw_text), keeping the hit on the label's line nearest the cell's column; the cell's own
    rectangle if no hit lies on that line."""
    core = re.sub(r"[^\d.,]", "", cell.text)
    for needle in dict.fromkeys(n for n in (cell.text, core) if n):
        on_line = [
            hit
            for hit in page.search_for(needle)
            if row.y0 - LINE_TOLERANCE <= (hit.y0 + hit.y1) / 2 <= row.y1 + LINE_TOLERANCE
        ]
        if on_line:
            return _rounded(tuple(min(on_line, key=lambda h: abs(h.x1 - cell.rect[2]))))
    return _rounded(cell.rect)


@dataclass(frozen=True)
class _Candidate:
    key: tuple[int, int, int]  # (tier, rank, reading order)
    context: PageContext
    row: TableRow
    cell: Cell
    year_matched: bool


def find_field(
    name: str,
    contexts: Sequence[PageContext],
    period_year: int | None,
    entries: Sequence[LabelEntry],
    log_context: str = "",
) -> ExtractedField | None:
    """One numeric field from its statement's pages, or None. Rows mentioning noncontrolling interests and rows
    without a number in the chosen column are skipped; exact labels beat fuzzy ones, then label priority, then
    reading order.

    Diluted EPS also takes, after the listed labels, any row saying "diluted"/"dilution" (rows about continuing
    operations after the others, discontinued operations never) and then the first row under a "... diluted"
    per-share heading. Total assets also takes, last, an unlabelled total row printed just before the
    "Liabilities ..." heading, also when that heading opens the next page.
    """
    per_share = name in PER_SHARE_FIELDS
    best: _Candidate | None = None
    order = 0
    seen_per_share = False
    diluted_section = False
    previous: tuple[PageContext, TableRow] | None = None  # the last row with a value, and its page
    inherited: dict[int, int] = {}

    def consider(key: tuple[int, int], context: PageContext, row: TableRow, cell: Cell, year_matched: bool) -> None:
        nonlocal best, order
        order += 1
        candidate = _Candidate((key[0], key[1], order), context, row, cell, year_matched)
        if best is None or candidate.key < best.key:
            best = candidate

    for context in contexts:
        table = context.table
        years = table.column_years
        if not years and inherited and max(inherited) < len(table.column_centres):
            years = inherited  # a continuation page without its own header: the statement's years carry on
        elif years:
            inherited = dict(years)
        choice = choose_column(table, period_year, years)
        if choice is None:
            continue
        column, year_matched = choice
        page_start = True  # before this page's first row with a value: an unlabelled total may carry over
        for row in table.rows:
            after_per_share = seen_per_share
            if PER_SHARE_RE.search(row.text):
                seen_per_share = True
            label = normalize_label(row.label)
            cell = row.cell(column)
            has_value = cell is not None and parse_number(cell.text) is not None
            if not has_value:
                if label:  # a heading opens (or closes) a "... diluted" per-share section
                    diluted_section = bool(DILUTED_RE.search(label)) and (
                        bool(PER_SHARE_RE.search(label)) or after_per_share
                    )
                if (
                    name == "total_assets"
                    and LIABILITIES_RE.search(label)
                    and previous is not None
                    and not previous[1].label
                    and (total := previous[1].cell(column)) is not None
                ):
                    consider((FUZZY, len(entries)), previous[0], previous[1], total, year_matched)
                # Headings at the top of the next page keep a carried-over total; a page number never resets it.
                if not page_start and any(c.isalpha() for c in label):
                    previous = None
                continue
            assert cell is not None
            page_start = False
            previous = (context, row)
            if not label or SKIP_LABEL_RE.search(label):
                continue
            if per_share and not TWO_DECIMALS_RE.search(cell.text):
                continue  # e.g. the "Diluted" weighted-average shares row
            if per_share and DISCONTINUED_RE.search(label):
                continue
            matched = match_row_label(label, entries)
            if per_share and matched is None:
                if DILUTED_RE.search(label):
                    matched = (EXACT, len(entries) + (1 if CONTINUING_RE.search(label) else 0))
                elif diluted_section:
                    matched = (EXACT, len(entries) + 2)
            if matched is None:
                continue
            if per_share and not PER_SHARE_RE.search(label) and not after_per_share:
                continue  # a bare "Diluted" row counts only after a "per share" line
            consider(matched, context, row, cell, year_matched)
    if best is None:
        return None

    tier = best.key[0]
    confidence = CONF_EXACT if tier == EXACT and best.year_matched else CONF_WEAK
    multiplier = Decimal(1)
    if not per_share:
        multiplier, found = page_multiplier(best.context.text, best.context.previous_text)
        if not found:
            confidence = min(confidence, CONF_WEAK)
            logger.warning(
                "%s: %s on page %d has no units on its page or the previous one; using multiplier 1",
                log_context or "extract",
                name,
                best.context.page_no,
            )
    return ExtractedField(
        name=name,
        raw_text=best.cell.text,
        value=scale(parse_number(best.cell.text), multiplier, per_share),
        multiplier=multiplier,
        page_no=best.context.page_no,
        bbox=locate_bbox(best.context.page, best.row, best.cell),
        method=ExtractionMethod.RULES,
        confidence=confidence,
        row_label=best.row.label,
    )


def find_numeric_fields(
    contexts: Mapping[Statement, Sequence[PageContext]],
    period_year: int | None,
    row_labels: Mapping[str, Sequence[LabelEntry]],
    log_context: str = "",
) -> dict[str, ExtractedField | None]:
    """The six numeric fields, each read from the pages of its statement (None when not found)."""
    return {
        name: find_field(
            name, contexts.get(FIELD_STATEMENT[name], ()), period_year, row_labels[name], log_context
        )
        for name in NUMERIC_FIELDS
    }
