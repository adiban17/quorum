"""Find statement pages and printed values in real filing PDFs, for the demo seed's provenance boxes."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

from quorum.db.status import Statement

HEADING_CHARS = 600  # a statement's title sits at the top of its page
MIN_NUMBERS = 15  # a statement page is a table: lots of grouped numbers
NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+")
HEADINGS: dict[Statement, re.Pattern[str]] = {
    Statement.INCOME: re.compile(r"STATEMENTS? OF (?:CONSOLIDATED )?(?:OPERATIONS|INCOME|EARNINGS)\b", re.IGNORECASE),
    Statement.BALANCE: re.compile(
        r"BALANCE SHEETS?|STATEMENTS? OF (?:CONSOLIDATED )?(?:FINANCIAL (?:POSITION|CONDITION)|CONDITION)\b",
        re.IGNORECASE,
    ),
    Statement.CASH_FLOW: re.compile(r"STATEMENTS? OF (?:CONSOLIDATED )?CASH FLOWS?\b", re.IGNORECASE),
}
FIELD_STATEMENT: dict[str, Statement] = {
    "revenue": Statement.INCOME,
    "net_income": Statement.INCOME,
    "eps_diluted": Statement.INCOME,
    "total_assets": Statement.BALANCE,
    "cash_and_equivalents": Statement.BALANCE,
    "operating_cash_flow": Statement.CASH_FLOW,
}
SAME_LINE_POINTS = 6.0


@dataclass(frozen=True)
class StatementHit:
    page_no: int  # 1-based within the document PDF
    score: float


@dataclass(frozen=True)
class Located:
    raw_text: str  # as printed, e.g. "391,035" or "(1,234)"
    multiplier: float  # value = printed number * multiplier
    bbox: list[float]  # [x0, y0, x1, y1] in PDF points


def _normalise(text: str) -> str:
    return " ".join(text.split())


def statement_score(text: str) -> dict[Statement, float]:
    """Score one page's text per statement: 0 unless the heading is near the top and the page is a table."""
    flat = _normalise(text)
    numbers = len(NUMBER_RE.findall(flat))
    if numbers < MIN_NUMBERS:
        return {}
    head = flat[:HEADING_CHARS]
    return {
        statement: min(1.0, numbers / 60)
        for statement, pattern in HEADINGS.items()
        if pattern.search(head)
    }


def find_statement_pages(doc: pymupdf.Document) -> dict[Statement, StatementHit]:
    """The best-scoring page per statement (ties go to the earlier page)."""
    best: dict[Statement, StatementHit] = {}
    for index, page in enumerate(doc):
        for statement, score in statement_score(page.get_text()).items():
            if statement not in best or score > best[statement].score:
                best[statement] = StatementHit(page_no=index + 1, score=round(score, 3))
    return best


def unit_divisors(text: str) -> list[float]:
    """Divisors to try for a USD amount, from the page's "(in millions / thousands)" note."""
    lowered = text.lower()
    if "in millions" in lowered:
        return [1e6]
    if "in thousands" in lowered:
        return [1e3]
    return [1e6, 1e3, 1.0]


def format_candidates(value: float, per_share: bool, divisors: list[float]) -> list[tuple[str, str, float]]:
    """(search text, printed text, multiplier) candidates for a value."""
    if per_share:
        digits = f"{abs(value):.2f}"
        return [(digits, f"({digits})" if value < 0 else digits, 1.0)]
    out = []
    for divisor in divisors:
        scaled = round(abs(value) / divisor)
        if scaled == 0:
            continue
        digits = f"{scaled:,}"
        out.append((digits, f"({digits})" if value < 0 else digits, divisor))
    return out


def find_value_bbox(
    page: pymupdf.Page, value: float, synonyms: list[str], per_share: bool = False
) -> Located | None:
    """Where a value is printed on a page, preferring the hit on the same line as a row label."""
    text = page.get_text()
    labels = [rect for synonym in synonyms for rect in page.search_for(synonym)]
    for search, printed, multiplier in format_candidates(value, per_share, unit_divisors(text)):
        hits = page.search_for(search)
        if not hits:
            continue
        if labels:

            def distance(rect: pymupdf.Rect) -> tuple[float, float]:
                right_of = [lab for lab in labels if rect.x0 >= lab.x0]
                pool = right_of or labels
                dy = min(abs((rect.y0 + rect.y1) / 2 - (lab.y0 + lab.y1) / 2) for lab in pool)
                return (dy if dy > SAME_LINE_POINTS else 0.0, rect.x0)

            rect = min(hits, key=distance)
        else:
            rect = min(hits, key=lambda r: (r.y0, r.x0))
        return Located(
            raw_text=printed,
            multiplier=multiplier,
            bbox=[round(rect.x0, 2), round(rect.y0, 2), round(rect.x1, 2), round(rect.y1, 2)],
        )
    return None
