"""Find the income statement, balance sheet and cash flow statement pages of a 10-K (Phase 5 Part B).

Each page gets signals once: a statement title in its top lines, its digit share, anchor rows and a penalty for
notes, indexes and tables of contents. The best page per statement is its main page; the following pages are
kept as continuation pages while they look like the same table carrying on.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import pymupdf

from quorum.db.status import Statement
from quorum.extract.schema import StatementHit

logger = logging.getLogger(__name__)

TOP_LINES = 10  # a statement's title sits in the first lines of its page
MAX_TITLE_CHARS = 80  # longer lines are sentences, not titles
# digits / non-space characters: a statement page is a table of numbers. Calibrated on the train 10-Ks: real
# statement pages render each "$" and label on its own line, so 95% of them score >= 0.15 (median 0.21), while
# prose pages (auditor's report, MD&A text, notes text) stay below 0.10.
DIGIT_SHARE_MIN = 0.12
W_TITLE, W_DIGITS, W_ANCHOR, PENALTY = 0.5, 0.2, 0.3, 0.6
MIN_SCORE = 0.6
MAX_CONTINUATION = 2
CONTINUATION_TOP_LINES = 15
CONTINUATION_NUMERIC_LINES = 5
TOC_ENTRY_LINES = 5
TITLE_ONLY_MAX_LINES = 8  # a page with a title and nothing else hands the title to the next page
TITLE_ONLY_DIGIT_SHARE = 0.05

TITLES: dict[Statement, re.Pattern[str]] = {
    Statement.INCOME: re.compile(
        r"CONSOLIDATED\s+STATEMENTS?\s+OF\s+(?:OPERATIONS|INCOME|EARNINGS)\b|CONSOLIDATED\s+INCOME\s+STATEMENTS?\b",
        re.IGNORECASE,
    ),
    Statement.BALANCE: re.compile(
        r"CONSOLIDATED\s+BALANCE\s+SHEETS?\b|STATEMENTS?\s+OF\s+FINANCIAL\s+(?:POSITION|CONDITION)\b", re.IGNORECASE
    ),
    Statement.CASH_FLOW: re.compile(r"CONSOLIDATED\s+STATEMENTS?\s+OF\s+CASH\s+FLOWS?\b", re.IGNORECASE),
}
TITLE_EXCLUDE: dict[Statement, re.Pattern[str]] = {Statement.INCOME: re.compile(r"COMPREHENSIVE", re.IGNORECASE)}
# A title is a heading, not part of a phrase: nothing may follow it except a parenthetical or "continued"
# ("(In millions)", "(continued)"), and the words before it (a company name, if any) may not end in a connector,
# so "Impact of derivatives on the Consolidated balance sheets", "ANALYSIS OF THE CONSOLIDATED STATEMENTS OF CASH
# FLOWS" and "CONSOLIDATED BALANCE SHEETS AND CASH FLOWS ANALYSIS" are not titles.
TITLE_SUFFIX_OK = re.compile(r"^(?:\([^)]*\))?\s*(?:[-\u2013\u2014,]\s*)?(?:\(?continued\)?)?$", re.IGNORECASE)
TITLE_PREFIX_STOP = re.compile(r"\b(?:the|our|of|on|in|to|from|for|and|analysis)\s*$", re.IGNORECASE)
# Any statement title (comprehensive income, equity, ...): a page with one does not continue another statement.
ANY_TITLE = re.compile(r"\bSTATEMENTS?\s+OF\s+(?:CONSOLIDATED\s+)?[A-Z]|\bBALANCE\s+SHEETS?\b", re.IGNORECASE)
ANCHORS: dict[Statement, re.Pattern[str]] = {
    Statement.INCOME: re.compile(r"\bnet\s+(?:income|earnings)\b", re.IGNORECASE),
    Statement.BALANCE: re.compile(r"\btotal\s+assets\b", re.IGNORECASE),
    Statement.CASH_FLOW: re.compile(r"\boperating\s+activities\b", re.IGNORECASE),
}
# A notes or index heading: a title-like top line that starts with "Notes to" / "Index to" (not a sentence that
# mentions "the notes to consolidated financial statements").
PENALTY_HEADING = re.compile(r"^(?:notes|index)\s+to\b", re.IGNORECASE)
TOC_HEADING = re.compile(r"\btable\s+of\s+contents\b|^\s*contents\s*$|^\s*index\s*$", re.IGNORECASE)
TOC_ENTRY = re.compile(r"^\s*(?:item\s+\d+[a-z]?\b|part\s+[ivx]+\b)|(?:\.\s*){3,}\d+\s*$", re.IGNORECASE)
NUMERIC_TOKEN = re.compile(r"(?<![\w.])\(?\$?\s?\d[\d,]*(?:\.\d+)?\)?(?![\w])")
EX13_RE = re.compile(r"\bexhibit\s+13\b", re.IGNORECASE)
EX13_CONTEXT = re.compile(
    r"incorporated\s+(?:herein\s+)?by\s+reference|annual\s+report\s+to\s+(?:share|stock)holders", re.IGNORECASE
)


@dataclass(frozen=True)
class PageSignals:
    titles: frozenset[Statement]  # statements whose title is in an eligible top line
    any_title: bool  # some statement title (of any kind) is in an eligible top line
    digit_share: float
    anchors: frozenset[Statement]
    penalty: bool
    numeric_top_lines: int  # lines with a number among the first CONTINUATION_TOP_LINES
    line_count: int = 0
    carried: bool = False  # the title came from the title-only page before this one


@dataclass(frozen=True)
class ClassifierResult:
    hits: dict[Statement, StatementHit]
    ex13: bool


def _lines(text: str) -> list[str]:
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def title_lines(lines: Sequence[str]) -> list[str]:
    """Top lines that may hold a title: at most MAX_TITLE_CHARS long and not ending with a period. Two consecutive
    top lines are also tried joined, for a title wrapped onto a second line ("... consolidated statements of" /
    "cash flows"), when the joined line still fits."""
    top = lines[:TOP_LINES]
    single = [line for line in top if len(line) <= MAX_TITLE_CHARS and not line.endswith(".")]
    joined = [
        f"{first} {second}"
        for first, second in pairwise(top)
        if not first.endswith(".") and not second.endswith(".") and len(first) + len(second) + 1 <= MAX_TITLE_CHARS
    ]
    return single + joined


def is_title(line: str, statement: Statement) -> bool:
    """The line is the statement's title: the title pattern, not excluded (Comprehensive Income), with only a
    parenthetical or "continued" after it and no connector word ending the text before it."""
    exclude = TITLE_EXCLUDE.get(statement)
    if exclude and exclude.search(line):
        return False
    for match in TITLES[statement].finditer(line):
        before, after = line[: match.start()], line[match.end() :].strip()
        if TITLE_SUFFIX_OK.match(after) and not TITLE_PREFIX_STOP.search(before):
            return True
    return False


def matched_titles(lines: Sequence[str]) -> frozenset[Statement]:
    return frozenset(s for line in title_lines(lines) for s in Statement if is_title(line, s))


def digit_share(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isdigit() for c in chars) / len(chars) if chars else 0.0


def is_toc_page(lines: Sequence[str]) -> bool:
    """A table of contents: a contents heading near the top and at least TOC_ENTRY_LINES Item/Part or dot-leader
    lines. The "Table of Contents" link at the top of every page of an SEC render alone does not count."""
    if not any(TOC_HEADING.search(line) for line in lines[:TOP_LINES]):
        return False
    return sum(1 for line in lines if TOC_ENTRY.search(line)) >= TOC_ENTRY_LINES


def page_signals(text: str) -> PageSignals:
    lines = _lines(text)
    top = lines[:TOP_LINES]
    return PageSignals(
        titles=matched_titles(lines),
        any_title=any(ANY_TITLE.search(line) for line in title_lines(lines)),
        digit_share=digit_share(text),
        anchors=frozenset(s for s, pattern in ANCHORS.items() if pattern.search(text)),
        penalty=any(PENALTY_HEADING.search(line) for line in title_lines(top)) or is_toc_page(lines),
        numeric_top_lines=sum(1 for line in lines[:CONTINUATION_TOP_LINES] if NUMERIC_TOKEN.search(line)),
        line_count=len(lines),
    )


def is_title_only(signals: PageSignals) -> bool:
    """A page holding a statement title and almost nothing else: the renderer pushed the table to the next page."""
    return (
        bool(signals.titles)
        and signals.line_count <= TITLE_ONLY_MAX_LINES
        and signals.digit_share < TITLE_ONLY_DIGIT_SHARE
    )


def carry_titles(signals: list[PageSignals]) -> list[PageSignals]:
    """A title-only page hands its titles to the next page when that page has no title of its own."""
    out = list(signals)
    for index in range(len(out) - 1):
        if is_title_only(out[index]) and not out[index + 1].any_title:
            out[index + 1] = replace(out[index + 1], titles=out[index + 1].titles | out[index].titles, carried=True)
    return out


def score_page(signals: PageSignals, statement: Statement) -> float:
    """0 unless the page has the statement's title and is a table; else title + digits + anchor - penalty."""
    if statement not in signals.titles or signals.digit_share <= DIGIT_SHARE_MIN:
        return 0.0
    score = W_TITLE + W_DIGITS
    if statement in signals.anchors:
        score += W_ANCHOR
    if signals.penalty:
        score -= PENALTY
    return round(score, 3)


def _continues(signals: PageSignals, statement: Statement) -> bool:
    new_title = signals.any_title and statement not in signals.titles  # "(continued)" keeps the same title
    carries_on = statement in signals.anchors or signals.numeric_top_lines >= CONTINUATION_NUMERIC_LINES
    return not new_title and signals.digit_share > DIGIT_SHARE_MIN and carries_on


def mentions_ex13(texts: Sequence[str]) -> bool:
    joined = "\n".join(texts)
    return bool(EX13_RE.search(joined) and EX13_CONTEXT.search(joined))


def classify_texts(texts: Sequence[str], first_page: int, log_context: str = "") -> ClassifierResult:
    """Statement hits for consecutive page texts; texts[0] is page first_page (1-based)."""
    signals = carry_titles([page_signals(text) for text in texts])
    best: dict[Statement, tuple[float, int]] = {}
    for index, page in enumerate(signals):
        for statement in Statement:
            score = score_page(page, statement)
            if score >= MIN_SCORE and (statement not in best or score > best[statement][0]):
                best[statement] = (score, index)  # strict >: ties go to the earlier page
    mains = {index for _score, index in best.values()}
    hits: dict[Statement, StatementHit] = {}
    for statement, (score, index) in best.items():
        pages = [first_page + index]
        following = index + 1
        while (
            len(pages) <= MAX_CONTINUATION
            and following < len(signals)
            and following not in mains
            and _continues(signals[following], statement)
        ):
            pages.append(first_page + following)
            following += 1
        hits[statement] = StatementHit(pages=pages, score=score)
    ex13 = not hits and mentions_ex13(texts)
    if ex13:
        logger.warning(
            "%s: no statement pages in pages %d-%d and the 10-K points to Exhibit 13; EX-13 statements are not "
            "handled in v1",
            log_context or "10-K",
            first_page,
            first_page + len(texts) - 1,
        )
    return ClassifierResult(hits={s: hits[s] for s in Statement if s in hits}, ex13=ex13)


def find_statement_pages(
    pdf: pymupdf.Document, first_page: int, last_page: int, log_context: str = ""
) -> dict[Statement, StatementHit]:
    """INCOME / BALANCE / CASH_FLOW -> pages (1-based in pdf, main page first) and score, for pages
    first_page..last_page. A statement that is not found is left out; a 10-K whose statements sit in an EX-13
    exhibit is logged and gives {}."""
    if not 1 <= first_page <= last_page <= pdf.page_count:
        raise ValueError(f"page range {first_page}-{last_page} is outside 1-{pdf.page_count}")
    texts = [pdf[number - 1].get_text() for number in range(first_page, last_page + 1)]
    return classify_texts(texts, first_page, log_context).hits
