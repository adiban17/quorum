"""Match a document to its SEC entity."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date

from rapidfuzz import fuzz, process
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from quorum.config import Settings, get_settings
from quorum.db.models import Company, SecFiling
from quorum.db.status import EntityStatus

logger = logging.getLogger(__name__)

STOP_WORDS = frozenset(
    {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "plc", "holdings", "group", "the"}
)
_PUNCT = re.compile(r"[\W_]+")
# SEC state/qualifier tags such as /DE/, /MD/, /NEW/, /NV: a slash, 2-4 letters, an optional slash. The lookahead
# stops it from cutting into a longer word after a slash ("Smith/Johnson" keeps "Johnson").
_SEC_TAG = re.compile(r"/[a-z]{2,4}/?(?![a-z])", re.IGNORECASE)


def normalise_name(name: str | None) -> str:
    """Strip SEC state tags (/DE/, /NEW/...), casefold, turn punctuation into spaces, drop corporate stop
    words and collapse spaces."""
    if not name:
        return ""
    words = _PUNCT.sub(" ", _SEC_TAG.sub(" ", name).casefold()).split()
    return " ".join(w for w in words if w not in STOP_WORDS)


@dataclass(frozen=True)
class _Choices:
    ciks: list[str]
    names: list[str]  # normalised, parallel to ciks


# (engine url, company count, max(updated_at)) -> normalised registry names. One cheap query checks the key,
# so a long-running worker sees a sec-sync and every test database gets its own entry.
_CACHE: dict[tuple[str, int, str], _Choices] = {}


def clear_name_cache() -> None:
    _CACHE.clear()


def _choices(session: Session) -> _Choices:
    count, updated = session.execute(select(func.count(Company.cik), func.max(Company.updated_at))).one()
    key = (session.get_bind().url.render_as_string(hide_password=True), int(count or 0), str(updated))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    rows = session.execute(
        select(Company.cik, Company.name).order_by(Company.in_universe.desc(), Company.cik)
    ).all()
    ciks: list[str] = []
    names: list[str] = []
    for cik, name in rows:
        normalised = normalise_name(name)
        if normalised:
            ciks.append(cik)
            names.append(normalised)
    choices = _Choices(ciks, names)
    _CACHE.clear()  # keep one entry per process; a changed registry replaces it
    _CACHE[key] = choices
    logger.debug("Entity name cache rebuilt: %d companies", len(ciks))
    return choices


def match_entity(
    session: Session, company_name: str | None, settings: Settings | None = None
) -> tuple[str | None, float, EntityStatus]:
    """Best registry match for an extracted company name: (cik, score 0-100, status).

    cik is None when the status is UNMATCHED. On a tied score a universe company wins, then the lower cik.
    """
    cfg = (settings or get_settings()).reconcile
    query = normalise_name(company_name)
    choices = _choices(session)
    if not query or not choices.names:
        return None, 0.0, EntityStatus.UNMATCHED
    best = process.extractOne(query, choices.names, scorer=fuzz.token_sort_ratio, processor=None)
    if best is None:
        return None, 0.0, EntityStatus.UNMATCHED
    _, score, index = best
    score = float(score)
    if score >= cfg.match_threshold:
        return choices.ciks[index], score, EntityStatus.MATCHED
    if score >= cfg.review_threshold:
        return choices.ciks[index], score, EntityStatus.NEEDS_REVIEW
    return None, score, EntityStatus.UNMATCHED


def find_filing(
    session: Session, cik: str, form: str, period_end: date | None, settings: Settings | None = None
) -> str | None:
    """Accession of the cik's filing of exactly this form whose report_date is within
    report_date_tolerance_days of period_end: nearest first, then newest filing_date, then accession."""
    if period_end is None:
        return None
    tolerance = (settings or get_settings()).reconcile.report_date_tolerance_days
    filings = session.execute(
        select(SecFiling.accession, SecFiling.report_date, SecFiling.filing_date).where(
            SecFiling.cik == cik, SecFiling.form == form, SecFiling.report_date.is_not(None)
        )
    ).all()
    candidates = [
        (abs((report_date - period_end).days), -filing_date.toordinal(), accession)
        for accession, report_date, filing_date in filings
        if abs((report_date - period_end).days) <= tolerance
    ]
    if not candidates:
        return None
    return min(candidates)[2]
