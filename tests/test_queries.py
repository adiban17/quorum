"""Tests for quorum.db.queries against a seeded demo database."""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from demo_support import NOW, DemoProject, build_demo_project, copy_db
from quorum.db import queries
from quorum.db.models import Assignment, Attachment, Email, Extraction, FieldCheck, Reconciliation
from quorum.db.session import get_session, make_engine
from quorum.db.status import (
    Decision,
    EmailSource,
    EventStatus,
    ExtractionMethod,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Queue,
)

PACKET_VALUES = {s.value for s in PacketStatus}
FILING_VALUES = {s.value for s in FilingStatus}


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> DemoProject:
    return build_demo_project(tmp_path_factory.mktemp("queries"))


@pytest.fixture
def engine(project: DemoProject, tmp_path: Path) -> Iterator[Engine]:
    """A private copy of the demo database, so writer tests cannot affect each other."""
    engine = make_engine(copy_db(project.demo_db, tmp_path / "demo.db"))
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine: Engine) -> Iterator[Session]:
    with get_session(engine) as session:
        yield session


def _is_utc(moment: datetime) -> bool:
    return moment.tzinfo is not None and moment.utcoffset() == timedelta(0)


# --------------------------------------------------------------------------- readers


def test_kpis(db: Session) -> None:
    kpis = queries.kpis(db, now=NOW)
    assert set(kpis) == {"emails_today", "packets", "documents", "pct_verified", "needs_review", "failed"}
    assert kpis["packets"] == 16
    assert kpis["failed"] == 3
    assert kpis["emails_today"] == 6
    assert kpis["needs_review"] == 6
    assert 0 < kpis["pct_verified"] < 100


def test_kpis_empty_database(db_session: Session) -> None:
    kpis = queries.kpis(db_session)
    assert kpis["pct_verified"] is None
    assert kpis["packets"] == kpis["emails_today"] == 0


@pytest.fixture
def new_york(monkeypatch: pytest.MonkeyPatch) -> Iterator[ZoneInfo]:
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield ZoneInfo("America/New_York")
    monkeypatch.undo()
    time.tzset()


def _email(session: Session, n: int, received_at: datetime) -> None:
    """Datetimes are stored as UTC (SQLite keeps the wall time and drops the offset)."""
    session.add(
        Email(message_id=f"<{n}@t>", sender="s@example.com", subject=f"mail {n}",
              received_at=received_at.astimezone(UTC),
              source=EmailSource.EML, raw_path=f"eml/{n}.eml")
    )


def test_emails_today_uses_the_local_calendar_day(db_session: Session, new_york: ZoneInfo) -> None:
    now = datetime(2026, 1, 15, 0, 5, tzinfo=new_york)  # 05:05 UTC
    _email(db_session, 1, datetime(2026, 1, 15, 0, 1, tzinfo=new_york))  # today, local and UTC
    _email(db_session, 2, datetime(2026, 1, 14, 23, 59, tzinfo=new_york))  # yesterday locally, today in UTC
    _email(db_session, 3, datetime(2026, 1, 14, 18, 0, tzinfo=new_york))  # 23:00 UTC on the 14th
    db_session.flush()
    assert queries.kpis(db_session, now=now)["emails_today"] == 1

    start, end = queries.local_day_bounds(now)
    assert start == datetime(2026, 1, 15, 5, 0, tzinfo=UTC)
    assert end - start == timedelta(hours=24)


def test_local_day_bounds_on_dst_change(new_york: ZoneInfo) -> None:
    start, end = queries.local_day_bounds(datetime(2026, 3, 8, 12, 0, tzinfo=new_york))  # spring forward
    assert end - start == timedelta(hours=23)


def test_latest_emails(db: Session) -> None:
    emails = queries.latest_emails(db, limit=5)
    assert list(emails.columns) == queries.LATEST_EMAIL_COLUMNS
    assert len(emails) == 5
    assert emails.subject.str.startswith("[DEMO]").all()
    assert set(emails.status) <= PACKET_VALUES
    assert all(_is_utc(t) for t in emails.received_at)
    assert emails.received_at.is_monotonic_decreasing


def test_packet_list_and_detail(db: Session) -> None:
    packets = queries.packet_list(db)
    assert list(packets.columns) == queries.PACKET_COLUMNS
    assert len(packets) == 16
    assert set(packets.status) <= PACKET_VALUES
    failed = packets[packets.status == PacketStatus.FAILED.value]
    assert failed.error.notna().all()

    detail = queries.packet_detail(db, int(packets.packet_id.iloc[0]))
    assert detail is not None
    assert detail["path"].startswith("demo/packets/demo_")
    assert detail["subject"].startswith("[DEMO]")
    assert _is_utc(detail["received_at"])
    assert queries.packet_detail(db, 99_999) is None


def test_documents_for_packet(db: Session) -> None:
    packets = queries.packet_list(db)
    routed = packets[packets.status == PacketStatus.ROUTED.value]
    docs = queries.documents_for_packet(db, int(routed.packet_id.iloc[0]))
    assert list(docs.columns) == queries.DOCUMENT_COLUMNS
    assert docs.doc_index.tolist() == list(range(1, len(docs) + 1))
    assert (docs.pages == docs.end_page - docs.start_page + 1).all()
    assert set(docs.filing_status.dropna()) <= FILING_VALUES
    assert queries.documents_for_packet(db, 99_999).empty


def test_tenk_documents(db: Session) -> None:
    tenks = queries.tenk_documents(db)
    assert list(tenks.columns) == queries.TENK_COLUMNS
    assert len(tenks) == 9
    assert tenks.filing_status.isna().sum() == 1  # the packet still at EXTRACTED
    assert set(tenks.filing_status.dropna()) <= FILING_VALUES
    assert (tenks.report_date.dropna() == date(2024, 6, 30)).all()


def _document_with(db: Session, status: FilingStatus) -> int:
    tenks = queries.tenk_documents(db)
    return int(tenks[tenks.filing_status == status.value].document_id.iloc[0])


def test_verification_detail(db: Session) -> None:
    detail = queries.verification_detail(db, _document_with(db, FilingStatus.MISMATCH))
    assert detail is not None
    company = detail["company"]
    assert company["cik"] and company["ticker"] and company["sector"]
    assert company["filing_index_url"] == queries.sec_index_url(company["cik"], company["accession"])
    assert company["filing_index_url"].startswith("https://www.sec.gov/Archives/edgar/data/")
    assert detail["reconciliation"]["filing_status"] == FilingStatus.MISMATCH.value

    fields = detail["fields"]
    assert list(fields.columns) == queries.FIELD_COLUMNS
    assert len(fields) == 6
    assert set(fields.status) <= {s.value for s in FieldCheckStatus}
    mismatch = fields[fields.status == FieldCheckStatus.MISMATCH.value].iloc[0]
    assert mismatch.diff_pct == pytest.approx(3.7)
    assert set(fields.method.dropna()) <= {ExtractionMethod.RULES.value, ExtractionMethod.HUMAN.value}
    located = fields[fields.bbox.notna()]
    assert not located.empty and all(len(b) == 4 for b in located.bbox)

    assert queries.verification_detail(db, 99_999) is None


def test_verification_detail_before_reconcile(db: Session) -> None:
    tenks = queries.tenk_documents(db)
    detail = queries.verification_detail(db, int(tenks[tenks.filing_status.isna()].document_id.iloc[0]))
    assert detail["company"] is None and detail["reconciliation"] is None
    assert detail["fields"].status.isna().all()  # extractions only
    assert detail["fields"].extracted.notna().any()


def test_sec_index_url() -> None:
    assert queries.sec_index_url("0000320193", "0000320193-25-000079") == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/0000320193-25-000079-index.htm"
    )


def test_assignments_filters(db: Session) -> None:
    every = queries.assignments(db)
    assert list(every.columns) == queries.ASSIGNMENT_COLUMNS
    assert len(every) == 28
    review = queries.assignments(db, queue=Queue.REVIEW)
    assert set(review.queue) == {Queue.REVIEW.value}
    assert review.reviewer_id.notna().all()
    undecided = queries.assignments(db, queue="review", decision=queries.UNDECIDED)
    assert undecided.decision.isna().all() and len(undecided) == 6
    corrected = queries.assignments(db, decision=Decision.CORRECTED)
    assert len(corrected) == 1 and corrected.note.notna().all()
    analyst = every.analyst_id.iloc[0]
    assert set(queries.assignments(db, analyst_id=analyst).analyst_id) == {analyst}
    with pytest.raises(ValueError):
        queries.assignments(db, queue="nonsense")


def test_pipeline_timeline(db: Session) -> None:
    packets = queries.packet_list(db)
    failed = int(packets[packets.status == PacketStatus.FAILED.value].packet_id.iloc[0])
    timeline = queries.pipeline_timeline(db, failed)
    assert list(timeline.columns) == queries.TIMELINE_COLUMNS
    assert timeline.created_at.is_monotonic_increasing
    assert set(timeline.status) <= {s.value for s in EventStatus}
    assert timeline.status.iloc[-1] == EventStatus.FAILED.value
    assert timeline.message.iloc[-1]
    assert queries.pipeline_timeline(db, 99_999).empty


def test_worker_heartbeat(db: Session, db_session: Session) -> None:
    beat = queries.worker_heartbeat(db, now=NOW)
    assert beat["age_seconds"] == pytest.approx(10)
    assert _is_utc(beat["last_seen"])
    assert queries.worker_heartbeat(db_session) == {"last_seen": None, "age_seconds": None, "message": None}


def test_demo_flags(db: Session, db_session: Session) -> None:
    assert queries.has_demo_data(db) and queries.is_demo_db(db)
    assert not queries.has_demo_data(db_session) and not queries.is_demo_db(db_session)
    _email(db, 1, NOW)
    db.flush()
    assert queries.has_demo_data(db) and not queries.is_demo_db(db)


# --------------------------------------------------------------------------- writers


def test_record_decision(engine: Engine) -> None:
    with get_session(engine) as db:
        item = queries.assignments(db, queue=Queue.REVIEW, decision=queries.UNDECIDED).iloc[0]
        queries.record_decision(db, int(item.assignment_id), Decision.APPROVED, "  looks fine  ", now=NOW)
    with get_session(engine) as db:
        row = db.get(Assignment, int(item.assignment_id))
        assert row.decision == Decision.APPROVED
        assert row.note == "looks fine"
        assert row.decided_at.replace(tzinfo=UTC) == NOW
        with pytest.raises(LookupError):
            queries.record_decision(db, 99_999, Decision.APPROVED, None)
        with pytest.raises(ValueError):
            queries.record_decision(db, int(item.assignment_id), "maybe", None)


def test_correct_value_adds_a_human_extraction(engine: Engine) -> None:
    with get_session(engine) as db:
        document_id = _document_with(db, FilingStatus.MISMATCH)
        before = queries.verification_detail(db, document_id)["fields"]
        field = before[before.status == FieldCheckStatus.MISMATCH.value].iloc[0]
        checks_before = [
            (c.extracted_value, c.status) for c in db.scalars(select(FieldCheck).order_by(FieldCheck.id))
        ]
        new_id = queries.correct_value(db, document_id, field.field, field.sec_value, "fixed column")
    with get_session(engine) as db:
        extraction = db.get(Extraction, new_id)
        assert extraction.method == ExtractionMethod.HUMAN
        assert extraction.raw_text == "fixed column"
        assert extraction.value == field.sec_value
        assert extraction.page_no == field.page_no
        assert extraction.bbox == field.bbox
        checks_after = [
            (c.extracted_value, c.status) for c in db.scalars(select(FieldCheck).order_by(FieldCheck.id))
        ]
        assert checks_after == checks_before  # field checks are never rewritten
        after = queries.verification_detail(db, document_id)["fields"].set_index("field").loc[field.field]
        assert after.extracted == field.sec_value
        assert after.method == ExtractionMethod.HUMAN.value
        assert after.diff_pct == pytest.approx(0)
        assert after.status == FieldCheckStatus.MISMATCH.value
        with pytest.raises(LookupError):
            queries.correct_value(db, 99_999, "revenue", 1.0, None)


def test_readers_return_plain_values(db: Session) -> None:
    frames = [
        queries.latest_emails(db),
        queries.packet_list(db),
        queries.tenk_documents(db),
        queries.assignments(db),
    ]
    for frame in frames:
        assert isinstance(frame, pd.DataFrame)
        for column in frame.columns:
            for value in frame[column].dropna():
                assert not hasattr(value, "_sa_instance_state")
                assert type(value) is not PacketStatus and type(value) is not Queue


def test_reconciliation_counts_match_assignments(db: Session) -> None:
    assert len(db.scalars(select(Reconciliation)).all()) == len(queries.assignments(db))
    assert db.scalar(select(Attachment.path)).startswith("demo/packets/")
