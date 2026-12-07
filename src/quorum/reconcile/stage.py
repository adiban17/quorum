"""Reconcile one classified document against SEC data and store the result."""

from __future__ import annotations

import logging
import re
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Document, Extraction, FieldCheck, Reconciliation, SecFiling
from quorum.db.status import EntityStatus, FieldCheckStatus, FilingStatus
from quorum.reconcile.entity import find_filing, match_entity
from quorum.reconcile.facts_check import CHECK_FIELDS, compare, sec_value
from quorum.reconcile.status import filing_status

logger = logging.getLogger(__name__)

FULL_FORMS = frozenset({"10-K"})
ENTITY_ONLY_FORMS = frozenset({"10-Q", "8-K"})
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def latest_extractions(session: Session, document_id: int) -> dict[str, Extraction]:
    """The newest extraction per field (created_at, then id), so a later HUMAN correction wins."""
    rows = session.scalars(
        select(Extraction)
        .where(Extraction.document_id == document_id)
        .order_by(Extraction.created_at.desc(), Extraction.id.desc())
    )
    latest: dict[str, Extraction] = {}
    for row in rows:
        latest.setdefault(row.field, row)
    return latest


def _text(extraction: Extraction | None) -> str | None:
    if extraction is None or extraction.raw_text is None:
        return None
    return extraction.raw_text.strip() or None


def parse_period_end(raw: str | None) -> date | None:
    """A strict ISO YYYY-MM-DD date, else None."""
    if raw is None or not _ISO_DATE.fullmatch(raw.strip()):
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _remove_existing(session: Session, document: Document) -> None:
    if document.reconciliation is not None:
        document.reconciliation = None  # delete-orphan; the database cascade removes its field_checks
        session.flush()


def reconcile_document(session: Session, document_id: int, settings: Settings) -> Reconciliation | None:
    """Reconcile a document and return its new Reconciliation, or None if the document is not reconciled.

    10-K main documents get entity + filing + six field checks; 10-Q and 8-K main documents get entity + filing
    lookup only (NOT_APPLICABLE); exhibits (EX-*) and any other doc_type get nothing. Any earlier
    reconciliation of the document is deleted first, so the stage can re-run. Flushes, never commits.
    """
    document = session.get(Document, document_id)
    if document is None:
        raise LookupError(f"document {document_id} not found")
    packet_id = document.packet_id
    _remove_existing(session, document)

    form = (document.doc_type or "").strip().upper()
    if form not in FULL_FORMS and form not in ENTITY_ONLY_FORMS:
        logger.info("packet_id=%s document=%s: doc_type %r is not reconciled", packet_id, document_id, form or None)
        return None

    extractions = latest_extractions(session, document_id)
    company_name = _text(extractions.get("company_name"))
    period_raw = _text(extractions.get("period_end"))
    period_end = parse_period_end(period_raw)
    cfg = settings.reconcile
    reasons: list[str] = []

    cik, score, entity_status = match_entity(session, company_name, settings)
    if company_name is None:
        reasons.append("no company_name extracted")
    elif entity_status == EntityStatus.UNMATCHED:
        reasons.append(f"no registry name close to {company_name!r} (best score {score:.1f} < {cfg.review_threshold:g})")
    elif entity_status == EntityStatus.NEEDS_REVIEW:
        reasons.append(f"entity match {score:.1f} below {cfg.match_threshold:g}")

    accession: str | None = None
    if cik is not None:
        if period_end is None:
            reasons.append("no period_end extracted" if period_raw is None else f"period_end {period_raw!r} is not ISO")
        else:
            accession = find_filing(session, cik, form, period_end, settings)
            if accession is None:
                reasons.append(f"no {form} within {cfg.report_date_tolerance_days} days of {period_end.isoformat()}")

    reconciliation = Reconciliation(
        document=document,
        matched_cik=cik,
        match_score=round(score / 100, 3),
        matched_accession=accession,
        entity_status=entity_status,
        filing_status=FilingStatus.NOT_APPLICABLE,
    )
    session.add(reconciliation)  # SQLAlchemy 2.0 does not cascade backref assignments into the session

    if form in FULL_FORMS:
        statuses: list[FieldCheckStatus] = []
        filing = session.get(SecFiling, accession) if accession is not None else None
        if cik is not None and filing is not None and filing.report_date is not None:
            # Facts are looked up at the filing's report_date (find_filing matched it within tolerance).
            for field in CHECK_FIELDS:
                found = sec_value(session, cik, field, filing.accession, filing.report_date, form, settings)
                extraction = extractions.get(field)
                extracted = extraction.value if extraction is not None else None
                sec = found[0] if found else None
                status, rel_diff = compare(field, extracted, sec, settings)
                statuses.append(status)
                reconciliation.field_checks.append(
                    FieldCheck(
                        field=field,
                        extracted_value=extracted,
                        sec_value=sec,
                        sec_concept=found[1] if found else None,
                        rel_diff=rel_diff,
                        status=status,
                    )
                )
        reconciliation.filing_status = filing_status(
            entity_status, accession is not None, document.doc_type_conf, statuses, settings
        )
        if document.doc_type_conf is None:
            reasons.append("no doc_type_conf")
        elif document.doc_type_conf < cfg.doc_conf_review:
            reasons.append(f"doc_type_conf {document.doc_type_conf:g} < {cfg.doc_conf_review:g}")
        if statuses:
            mismatched = [c.field for c in reconciliation.field_checks if c.status == FieldCheckStatus.MISMATCH]
            if mismatched:
                reasons.append("mismatch: " + ", ".join(mismatched))
            matches = statuses.count(FieldCheckStatus.MATCH)
            if matches < len(statuses):
                reasons.append(f"{matches}/{len(statuses)} fields match")

    reconciliation.reason = "; ".join(reasons) or None
    session.flush()
    logger.info(
        "packet_id=%s document=%s: %s entity %s (%.1f) accession %s -> %s",
        packet_id,
        document_id,
        form,
        entity_status,
        score,
        accession,
        reconciliation.filing_status,
    )
    return reconciliation
