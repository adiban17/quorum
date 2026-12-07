"""Assign documents to analysts by sector, role and capacity."""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sqlalchemy import delete, func, select
from sqlalchemy.orm import InstrumentedAttribute, Session

from quorum.config import ConfigError, Settings, get_settings
from quorum.db.models import Assignment, Company, Document
from quorum.db.status import EntityStatus, FilingStatus, Queue

logger = logging.getLogger(__name__)

GENERAL = "General"
ROLE_ANALYST = "analyst"
ROLE_REVIEWER = "reviewer"
REVIEW_FILING = frozenset(
    {FilingStatus.MISMATCH, FilingStatus.PARTIAL, FilingStatus.NEEDS_REVIEW, FilingStatus.UNMATCHED_ENTITY}
)


class RoutingError(RuntimeError):
    """Raised when no analyst or reviewer can take a document."""


@dataclass(frozen=True)
class SicRange:
    start: int
    end: int
    sector: str


@dataclass(frozen=True)
class Analyst:
    id: str
    name: str
    sector: str
    role: str
    capacity: int | None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError as exc:
        raise ConfigError(f"{path} not found") from exc


def _read_csv(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ConfigError(f"{path} is missing column(s): {', '.join(missing)}")
        return [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]


def load_sector_map(path: Path) -> tuple[SicRange, ...]:
    """SIC ranges in file order (first match wins). Bad rows raise ConfigError."""
    path = path.resolve()
    return _load_sector_map(path, _mtime(path))


@lru_cache(maxsize=4)
def _load_sector_map(path: Path, _mtime: float) -> tuple[SicRange, ...]:
    ranges: list[SicRange] = []
    for line, row in enumerate(_read_csv(path, ("sic_start", "sic_end", "sector")), start=2):
        try:
            start, end = int(row["sic_start"]), int(row["sic_end"])
        except ValueError as exc:
            raise ConfigError(f"{path} line {line}: sic_start/sic_end must be integers") from exc
        if start > end or not row["sector"]:
            raise ConfigError(f"{path} line {line}: needs sic_start <= sic_end and a sector")
        ranges.append(SicRange(start, end, row["sector"]))
    return tuple(ranges)


def sector_for_sic(sic: str | int | None, ranges: Sequence[SicRange] | None = None) -> str:
    """The sector of the first range containing sic, else "General" (also for a missing or non-numeric sic)."""
    if ranges is None:
        ranges = load_sector_map(get_settings().paths.sector_map)
    try:
        code = int(str(sic).strip()) if sic is not None else None
    except ValueError:
        code = None
    if code is None:
        return GENERAL
    return next((r.sector for r in ranges if r.start <= code <= r.end), GENERAL)


def load_analysts(path: Path) -> tuple[Analyst, ...]:
    """People from analysts.csv (id, name, sector, role, capacity). capacity is read but not enforced."""
    path = path.resolve()
    return _load_analysts(path, _mtime(path))


@lru_cache(maxsize=4)
def _load_analysts(path: Path, _mtime: float) -> tuple[Analyst, ...]:
    people: list[Analyst] = []
    for line, row in enumerate(_read_csv(path, ("id", "name", "sector", "role")), start=2):
        if not row["id"] or not row["role"]:
            raise ConfigError(f"{path} line {line}: id and role are required")
        capacity_raw = row.get("capacity", "")
        try:
            capacity = int(capacity_raw) if capacity_raw else None
        except ValueError as exc:
            raise ConfigError(f"{path} line {line}: capacity must be an integer") from exc
        people.append(Analyst(row["id"], row["name"], row["sector"], row["role"].lower(), capacity))
    if not people:
        raise ConfigError(f"{path} lists nobody")
    return tuple(people)


def _open_load(session: Session, column: InstrumentedAttribute[str] | InstrumentedAttribute[str | None]) -> dict[str, int]:
    """Open (undecided) assignments per person in column (analyst_id or reviewer_id)."""
    rows = session.execute(
        select(column, func.count()).where(Assignment.decision.is_(None), column.is_not(None)).group_by(column)
    ).all()
    return {key: count for key, count in rows}


def _least_loaded(people: Sequence[Analyst], load: dict[str, int]) -> Analyst:
    return min(people, key=lambda a: (load.get(a.id, 0), a.id))


def document_sector(session: Session, entity_status: EntityStatus, cik: str | None, ranges: Sequence[SicRange]) -> str:
    """General for an UNMATCHED entity; else companies.sector, else the SIC map, else General."""
    if entity_status == EntityStatus.UNMATCHED or cik is None:
        return GENERAL
    company = session.get(Company, cik)
    if company is None:
        return GENERAL
    if company.sector and company.sector.strip():
        return company.sector.strip()
    return sector_for_sic(company.sic, ranges)


def route_document(session: Session, document_id: int, settings: Settings) -> Assignment | None:
    """Assign a reconciled document to the least-loaded analyst of its sector, and to a reviewer if it needs
    review. Returns None when the document has no reconciliation.

    Replaces the document's undecided assignment; decided assignments are never touched. Flushes, never commits.
    """
    document = session.get(Document, document_id)
    if document is None:
        raise LookupError(f"document {document_id} not found")
    recon = document.reconciliation
    if recon is None:
        logger.info("packet_id=%s document=%s: not reconciled, not routed", document.packet_id, document_id)
        return None

    session.execute(
        delete(Assignment).where(Assignment.document_id == document_id, Assignment.decision.is_(None))
    )
    session.expire(document, ["assignments"])
    session.flush()

    people = load_analysts(settings.paths.analysts_csv)
    ranges = load_sector_map(settings.paths.sector_map)
    sector = document_sector(session, recon.entity_status, recon.matched_cik, ranges)
    analysts = [a for a in people if a.role == ROLE_ANALYST and a.sector == sector]
    if not analysts:
        analysts = [a for a in people if a.role == ROLE_ANALYST and a.sector == GENERAL]
    if not analysts:
        raise RoutingError(f"{settings.paths.analysts_csv} has no analyst for sector {sector!r} and no General analyst")
    analyst = _least_loaded(analysts, _open_load(session, Assignment.analyst_id))

    review = (
        recon.filing_status in REVIEW_FILING
        or document.needs_review
        or recon.entity_status != EntityStatus.MATCHED
    )
    reviewer: Analyst | None = None
    if review:
        reviewers = [a for a in people if a.role == ROLE_REVIEWER]
        if not reviewers:
            raise RoutingError(f"{settings.paths.analysts_csv} has no reviewer")
        reviewer = _least_loaded(reviewers, _open_load(session, Assignment.reviewer_id))

    assignment = Assignment(
        document_id=document_id,
        analyst_id=analyst.id,
        reviewer_id=reviewer.id if reviewer else None,
        queue=Queue.REVIEW if review else Queue.AUTO_CLEARED,
    )
    session.add(assignment)
    session.flush()
    logger.info(
        "packet_id=%s document=%s: %s -> %s (%s)%s",
        document.packet_id,
        document_id,
        recon.filing_status,
        analyst.id,
        sector,
        f", review by {reviewer.id}" if reviewer else ", auto-cleared",
    )
    return assignment
