"""Read-only queries for the UI, plus the two Work Queue writers.

Every function takes a Session and returns plain dicts or pandas DataFrames (never ORM objects). Enum columns come
back as their string values (quorum.db.status) and datetimes as timezone-aware UTC. The writers flush and never
commit: the caller's get_session() commits.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from quorum.db.models import (
    Assignment,
    Attachment,
    Company,
    Document,
    Email,
    Extraction,
    FieldCheck,
    Packet,
    PipelineEvent,
    Reconciliation,
    SecFiling,
)
from quorum.db.status import (
    Decision,
    EventStatus,
    ExtractionMethod,
    FilingStatus,
    PacketStatus,
    Queue,
)

logger = logging.getLogger(__name__)

DEMO_PREFIX = "[DEMO]"
UNDECIDED = "none"  # assignments(decision=UNDECIDED) selects rows with no decision yet
TENK = "10-K"

LATEST_EMAIL_COLUMNS = ["received_at", "sender", "subject", "attachments", "packet_id", "status", "documents"]
PACKET_COLUMNS = [
    "packet_id", "received_at", "attachment", "status", "current_stage", "page_count", "documents", "error",
]
DOCUMENT_COLUMNS = [
    "document_id", "doc_index", "start_page", "end_page", "pages", "doc_type", "doc_type_conf", "needs_review",
    "path", "ticker", "company", "entity_status", "filing_status",
]
TENK_COLUMNS = ["document_id", "packet_id", "ticker", "company", "accession", "report_date", "filing_status"]
FIELD_COLUMNS = [
    "field", "extracted", "sec_value", "sec_concept", "diff_pct", "status", "method", "page_no", "bbox",
    "raw_text", "confidence",
]
ASSIGNMENT_COLUMNS = [
    "assignment_id", "document_id", "packet_id", "ticker", "doc_type", "filing_status", "analyst_id",
    "reviewer_id", "queue", "decision", "assigned_at", "decided_at", "note",
]
TIMELINE_COLUMNS = ["stage", "status", "created_at", "duration_ms", "message"]


# --------------------------------------------------------------------------- helpers


def _value(member: Any) -> Any:
    """An enum member as its stored value; anything else unchanged."""
    return member.value if isinstance(member, StrEnum) else member


def _utc(moment: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; every stored datetime is UTC."""
    if moment is None:
        return None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _naive_utc(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(tzinfo=None)


def local_day_bounds(now: datetime) -> tuple[datetime, datetime]:
    """Start and end (UTC, aware) of the system-local calendar day that contains now."""
    local_day = now.astimezone().date()
    start = datetime.combine(local_day, datetime.min.time()).astimezone()  # naive -> system local time
    end = datetime.combine(local_day + timedelta(days=1), datetime.min.time()).astimezone()
    return start.astimezone(UTC), end.astimezone(UTC)


def sec_index_url(cik: str, accession: str) -> str:
    """The EDGAR filing index page for an accession (a link only; the UI never fetches it)."""
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
        f"{accession.replace('-', '')}/{accession}-index.htm"
    )


def _diff_pct(extracted: float | None, sec_value: float | None) -> float | None:
    if extracted is None or sec_value is None or sec_value == 0:
        return None
    return (extracted - sec_value) / abs(sec_value) * 100


# --------------------------------------------------------------------------- readers


def kpis(session: Session, now: datetime | None = None) -> dict[str, Any]:
    """Headline numbers. emails_today counts the system-local calendar day containing now.

    pct_verified is VERIFIED over reconciliations that are not NOT_APPLICABLE (None when there are none);
    needs_review counts undecided review-queue assignments; failed counts FAILED packets.
    """
    now = now or datetime.now(UTC)
    start, end = local_day_bounds(now)
    emails_today = session.scalar(
        select(func.count(Email.id)).where(
            Email.received_at >= _naive_utc(start), Email.received_at < _naive_utc(end)
        )
    )
    applicable = session.scalar(
        select(func.count(Reconciliation.id)).where(
            Reconciliation.filing_status != FilingStatus.NOT_APPLICABLE
        )
    )
    verified = session.scalar(
        select(func.count(Reconciliation.id)).where(Reconciliation.filing_status == FilingStatus.VERIFIED)
    )
    return {
        "emails_today": emails_today or 0,
        "packets": session.scalar(select(func.count(Packet.id))) or 0,
        "documents": session.scalar(select(func.count(Document.id))) or 0,
        "pct_verified": (verified or 0) / applicable * 100 if applicable else None,
        "needs_review": session.scalar(
            select(func.count(Assignment.id)).where(
                Assignment.queue == Queue.REVIEW, Assignment.decision.is_(None)
            )
        )
        or 0,
        "failed": session.scalar(
            select(func.count(Packet.id)).where(Packet.status == PacketStatus.FAILED)
        )
        or 0,
    }


def _document_counts(session: Session, packet_ids: list[int]) -> dict[int, int]:
    if not packet_ids:
        return {}
    rows = session.execute(
        select(Document.packet_id, func.count(Document.id))
        .where(Document.packet_id.in_(packet_ids))
        .group_by(Document.packet_id)
    )
    return {packet_id: count for packet_id, count in rows}


def latest_emails(session: Session, limit: int = 20) -> pd.DataFrame:
    """The newest emails, one row each, with their attachments and the first packet's status."""
    emails = session.execute(
        select(Email.id, Email.received_at, Email.sender, Email.subject)
        .order_by(Email.received_at.desc(), Email.id.desc())
        .limit(limit)
    ).all()
    email_ids = [row.id for row in emails]
    attachments: dict[int, list[str]] = {}
    packets: dict[int, tuple[int, Any]] = {}
    if email_ids:
        rows = session.execute(
            select(Attachment.email_id, Attachment.filename, Packet.id, Packet.status)
            .outerjoin(Packet, Packet.attachment_id == Attachment.id)
            .where(Attachment.email_id.in_(email_ids))
            .order_by(Attachment.id)
        )
        for email_id, filename, packet_id, status in rows:
            attachments.setdefault(email_id, []).append(filename)
            if packet_id is not None and email_id not in packets:
                packets[email_id] = (packet_id, status)
    counts = _document_counts(session, [pid for pid, _ in packets.values()])
    records = []
    for row in emails:
        packet_id, status = packets.get(row.id, (None, None))
        records.append(
            {
                "received_at": _utc(row.received_at),
                "sender": row.sender,
                "subject": row.subject,
                "attachments": ", ".join(attachments.get(row.id, [])),
                "packet_id": packet_id,
                "status": _value(status),
                "documents": counts.get(packet_id, 0) if packet_id is not None else 0,
            }
        )
    return pd.DataFrame(records, columns=LATEST_EMAIL_COLUMNS)


def packet_list(session: Session) -> pd.DataFrame:
    """Every packet, newest email first."""
    rows = session.execute(
        select(
            Packet.id,
            Email.received_at,
            Attachment.filename,
            Packet.status,
            Packet.current_stage,
            Packet.page_count,
            Packet.error,
        )
        .join(Attachment, Packet.attachment_id == Attachment.id)
        .join(Email, Attachment.email_id == Email.id)
        .order_by(Email.received_at.desc(), Packet.id.desc())
    ).all()
    counts = _document_counts(session, [row.id for row in rows])
    records = [
        {
            "packet_id": row.id,
            "received_at": _utc(row.received_at),
            "attachment": row.filename,
            "status": _value(row.status),
            "current_stage": row.current_stage,
            "page_count": row.page_count,
            "documents": counts.get(row.id, 0),
            "error": row.error,
        }
        for row in rows
    ]
    return pd.DataFrame(records, columns=PACKET_COLUMNS)


def packet_detail(session: Session, packet_id: int) -> dict[str, Any] | None:
    """One packet with its attachment and email, or None if it does not exist."""
    row = session.execute(
        select(Packet, Attachment, Email)
        .join(Attachment, Packet.attachment_id == Attachment.id)
        .join(Email, Attachment.email_id == Email.id)
        .where(Packet.id == packet_id)
    ).first()
    if row is None:
        return None
    packet, attachment, email = row
    return {
        "packet_id": packet.id,
        "status": _value(packet.status),
        "current_stage": packet.current_stage,
        "error": packet.error,
        "page_count": packet.page_count,
        "path": packet.path,
        "created_at": _utc(packet.created_at),
        "updated_at": _utc(packet.updated_at),
        "attachment": attachment.filename,
        "sha256": attachment.sha256,
        "size_bytes": attachment.size_bytes,
        "subject": email.subject,
        "sender": email.sender,
        "received_at": _utc(email.received_at),
    }


def documents_for_packet(session: Session, packet_id: int) -> pd.DataFrame:
    """A packet's documents in order, with the matched company and reconciliation status if any."""
    rows = session.execute(
        select(Document, Reconciliation.entity_status, Reconciliation.filing_status, Company.ticker, Company.name)
        .outerjoin(Reconciliation, Reconciliation.document_id == Document.id)
        .outerjoin(Company, Company.cik == Reconciliation.matched_cik)
        .where(Document.packet_id == packet_id)
        .order_by(Document.doc_index)
    ).all()
    records = [
        {
            "document_id": doc.id,
            "doc_index": doc.doc_index,
            "start_page": doc.start_page,
            "end_page": doc.end_page,
            "pages": doc.end_page - doc.start_page + 1,
            "doc_type": doc.doc_type,
            "doc_type_conf": doc.doc_type_conf,
            "needs_review": bool(doc.needs_review),
            "path": doc.path,
            "ticker": ticker,
            "company": name,
            "entity_status": _value(entity_status),
            "filing_status": _value(filing_status),
        }
        for doc, entity_status, filing_status, ticker, name in rows
    ]
    return pd.DataFrame(records, columns=DOCUMENT_COLUMNS)


def tenk_documents(session: Session) -> pd.DataFrame:
    """Every document classified as a 10-K; company and status are None until it is reconciled."""
    rows = session.execute(
        select(
            Document.id,
            Document.packet_id,
            Company.ticker,
            Company.name,
            Reconciliation.matched_accession,
            SecFiling.report_date,
            Reconciliation.filing_status,
        )
        .outerjoin(Reconciliation, Reconciliation.document_id == Document.id)
        .outerjoin(Company, Company.cik == Reconciliation.matched_cik)
        .outerjoin(SecFiling, SecFiling.accession == Reconciliation.matched_accession)
        .where(Document.doc_type == TENK)
        .order_by(Company.ticker, SecFiling.report_date.desc(), Document.id)
    ).all()
    records = [
        {
            "document_id": row.id,
            "packet_id": row.packet_id,
            "ticker": row.ticker,
            "company": row.name,
            "accession": row.matched_accession,
            "report_date": row.report_date,
            "filing_status": _value(row.filing_status),
        }
        for row in rows
    ]
    return pd.DataFrame(records, columns=TENK_COLUMNS)


def _latest_extractions(session: Session, document_id: int) -> dict[str, Extraction]:
    rows = session.scalars(
        select(Extraction)
        .where(Extraction.document_id == document_id)
        .order_by(Extraction.created_at, Extraction.id)
    )
    latest: dict[str, Extraction] = {}
    for extraction in rows:
        latest[extraction.field] = extraction  # later rows win
    return latest


def verification_detail(session: Session, document_id: int) -> dict[str, Any] | None:
    """Company card, reconciliation and one row per field for a document, or None if it does not exist.

    "extracted" is the newest extraction (a human correction wins); "status" is the field check's verdict from
    the last reconcile, which a correction does not change.
    """
    document = session.get(Document, document_id)
    if document is None:
        return None
    reconciliation = session.scalar(select(Reconciliation).where(Reconciliation.document_id == document_id))
    company: dict[str, Any] | None = None
    recon: dict[str, Any] | None = None
    checks: list[FieldCheck] = []
    if reconciliation is not None:
        recon = {
            "entity_status": _value(reconciliation.entity_status),
            "filing_status": _value(reconciliation.filing_status),
            "match_score": reconciliation.match_score,
            "matched_cik": reconciliation.matched_cik,
            "matched_accession": reconciliation.matched_accession,
            "reason": reconciliation.reason,
        }
        checks = list(
            session.scalars(
                select(FieldCheck)
                .where(FieldCheck.reconciliation_id == reconciliation.id)
                .order_by(FieldCheck.id)
            )
        )
        if reconciliation.matched_cik:
            row = session.get(Company, reconciliation.matched_cik)
            if row is not None:
                accession = reconciliation.matched_accession
                filing = session.get(SecFiling, accession) if accession else None
                company = {
                    "name": row.name,
                    "cik": row.cik,
                    "ticker": row.ticker,
                    "sector": row.sector,
                    "accession": accession,
                    "form": filing.form if filing else None,
                    "report_date": filing.report_date if filing else None,
                    "filing_index_url": sec_index_url(row.cik, accession) if accession else None,
                }

    latest = _latest_extractions(session, document_id)
    records = []
    seen: set[str] = set()
    for check in checks:
        seen.add(check.field)
        extraction = latest.get(check.field)
        extracted = extraction.value if extraction is not None else check.extracted_value
        records.append(_field_record(check.field, extracted, check, extraction))
    for field, extraction in latest.items():
        if field not in seen:
            records.append(_field_record(field, extraction.value, None, extraction))
    return {
        "document": {
            "document_id": document.id,
            "packet_id": document.packet_id,
            "doc_type": document.doc_type,
            "start_page": document.start_page,
            "end_page": document.end_page,
            "path": document.path,
        },
        "company": company,
        "reconciliation": recon,
        "fields": pd.DataFrame(records, columns=FIELD_COLUMNS),
    }


def _field_record(
    field: str, extracted: float | None, check: FieldCheck | None, extraction: Extraction | None
) -> dict[str, Any]:
    sec_value = check.sec_value if check is not None else None
    return {
        "field": field,
        "extracted": extracted,
        "sec_value": sec_value,
        "sec_concept": check.sec_concept if check is not None else None,
        "diff_pct": _diff_pct(extracted, sec_value),
        "status": _value(check.status) if check is not None else None,
        "method": _value(extraction.method) if extraction is not None else None,
        "page_no": extraction.page_no if extraction is not None else None,
        "bbox": list(extraction.bbox) if extraction is not None and extraction.bbox else None,
        "raw_text": extraction.raw_text if extraction is not None else None,
        "confidence": extraction.confidence if extraction is not None else None,
    }


def assignments(
    session: Session,
    analyst_id: str | None = None,
    queue: Queue | str | None = None,
    decision: Decision | str | None = None,
) -> pd.DataFrame:
    """Assignments, newest first. decision=UNDECIDED ("none") selects rows without a decision."""
    stmt = (
        select(
            Assignment,
            Document.packet_id,
            Document.doc_type,
            Company.ticker,
            Reconciliation.filing_status,
        )
        .join(Document, Assignment.document_id == Document.id)
        .outerjoin(Reconciliation, Reconciliation.document_id == Document.id)
        .outerjoin(Company, Company.cik == Reconciliation.matched_cik)
        .order_by(Assignment.assigned_at.desc(), Assignment.id.desc())
    )
    if analyst_id is not None:
        stmt = stmt.where(Assignment.analyst_id == analyst_id)
    if queue is not None:
        stmt = stmt.where(Assignment.queue == Queue(queue))
    if decision == UNDECIDED:
        stmt = stmt.where(Assignment.decision.is_(None))
    elif decision is not None:
        stmt = stmt.where(Assignment.decision == Decision(decision))
    records = [
        {
            "assignment_id": a.id,
            "document_id": a.document_id,
            "packet_id": packet_id,
            "ticker": ticker,
            "doc_type": doc_type,
            "filing_status": _value(filing_status),
            "analyst_id": a.analyst_id,
            "reviewer_id": a.reviewer_id,
            "queue": _value(a.queue),
            "decision": _value(a.decision),
            "assigned_at": _utc(a.assigned_at),
            "decided_at": _utc(a.decided_at),
            "note": a.note,
        }
        for a, packet_id, doc_type, ticker, filing_status in session.execute(stmt)
    ]
    return pd.DataFrame(records, columns=ASSIGNMENT_COLUMNS)


def pipeline_timeline(session: Session, packet_id: int) -> pd.DataFrame:
    """A packet's pipeline events in time order."""
    rows = session.scalars(
        select(PipelineEvent)
        .where(PipelineEvent.packet_id == packet_id)
        .order_by(PipelineEvent.created_at, PipelineEvent.id)
    )
    records = [
        {
            "stage": event.stage,
            "status": _value(event.status),
            "created_at": _utc(event.created_at),
            "duration_ms": event.duration_ms,
            "message": event.message,
        }
        for event in rows
    ]
    return pd.DataFrame(records, columns=TIMELINE_COLUMNS)


def worker_heartbeat(session: Session, now: datetime | None = None) -> dict[str, Any]:
    """The newest worker heartbeat: last_seen, age_seconds and message (all None if there is none)."""
    event = session.scalar(
        select(PipelineEvent)
        .where(PipelineEvent.status == EventStatus.HEARTBEAT)
        .order_by(PipelineEvent.created_at.desc(), PipelineEvent.id.desc())
        .limit(1)
    )
    if event is None:
        return {"last_seen": None, "age_seconds": None, "message": None}
    last_seen = _utc(event.created_at)
    assert last_seen is not None
    age = ((now or datetime.now(UTC)) - last_seen).total_seconds()
    return {"last_seen": last_seen, "age_seconds": max(age, 0.0), "message": event.message}


def has_demo_data(session: Session) -> bool:
    """True if any email subject starts with "[DEMO]"."""
    return session.scalar(
        select(func.count(Email.id)).where(Email.subject.startswith(DEMO_PREFIX, autoescape=True))
    ) > 0


def is_demo_db(session: Session) -> bool:
    """True if the database has emails and every subject starts with "[DEMO]"."""
    total = session.scalar(select(func.count(Email.id))) or 0
    real = session.scalar(
        select(func.count(Email.id)).where(~Email.subject.startswith(DEMO_PREFIX, autoescape=True))
    )
    return total > 0 and real == 0


# --------------------------------------------------------------------------- writers


def record_decision(
    session: Session,
    assignment_id: int,
    decision: Decision | str,
    note: str | None,
    now: datetime | None = None,
) -> None:
    """Set an assignment's decision, decided_at and note. Raises LookupError for an unknown id."""
    assignment = session.get(Assignment, assignment_id)
    if assignment is None:
        raise LookupError(f"assignment {assignment_id} not found")
    assignment.decision = Decision(decision)
    assignment.decided_at = (now or datetime.now(UTC)).astimezone(UTC)
    assignment.note = (note or "").strip() or None
    session.flush()
    logger.info(
        "packet_id=%s: assignment %d %s", assignment.document.packet_id, assignment_id, assignment.decision
    )


def correct_value(
    session: Session, document_id: int, field: str, value: float, note: str | None
) -> int:
    """Insert a human extraction for a field and return its id.

    page_no and bbox are copied from the field's newest extraction; the note goes in raw_text. Field checks are
    never rewritten here: a field's status changes only when the document is reconciled again.
    """
    document = session.get(Document, document_id)
    if document is None:
        raise LookupError(f"document {document_id} not found")
    previous = _latest_extractions(session, document_id).get(field)
    extraction = Extraction(
        document_id=document_id,
        field=field,
        raw_text=(note or "").strip() or None,
        value=float(value),
        multiplier=1.0,
        page_no=previous.page_no if previous is not None else None,
        bbox=list(previous.bbox) if previous is not None and previous.bbox else None,
        method=ExtractionMethod.HUMAN,
        confidence=1.0,
    )
    session.add(extraction)
    session.flush()
    logger.info("packet_id=%s: document %d %s corrected to %s", document.packet_id, document_id, field, value)
    return extraction.id


__all__ = [
    "DEMO_PREFIX",
    "UNDECIDED",
    "assignments",
    "correct_value",
    "documents_for_packet",
    "has_demo_data",
    "is_demo_db",
    "kpis",
    "latest_emails",
    "local_day_bounds",
    "packet_detail",
    "packet_list",
    "pipeline_timeline",
    "record_decision",
    "sec_index_url",
    "tenk_documents",
    "verification_detail",
    "worker_heartbeat",
]

