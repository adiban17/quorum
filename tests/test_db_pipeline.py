"""Tests for the pipeline tables: enum CHECK constraints, cascades, SET NULL and unique constraints."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import pytest
from sqlalchemy import Engine, delete, func, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from quorum.db.models import (
    Assignment,
    Attachment,
    Document,
    Email,
    Extraction,
    FieldCheck,
    Packet,
    PipelineEvent,
    Reconciliation,
    StatementPage,
)
from quorum.db.session import get_session
from quorum.db.status import (
    Decision,
    EmailSource,
    EntityStatus,
    EventStatus,
    ExtractionMethod,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Queue,
    Statement,
)

# (table, column, enum, CHECK constraint name)
ENUM_COLUMNS: list[tuple[str, str, type[StrEnum], str]] = [
    ("emails", "source", EmailSource, "ck_emails_source"),
    ("packets", "status", PacketStatus, "ck_packets_status"),
    ("statement_pages", "statement", Statement, "ck_statement_pages_statement"),
    ("extractions", "method", ExtractionMethod, "ck_extractions_method"),
    ("reconciliations", "entity_status", EntityStatus, "ck_reconciliations_entity_status"),
    ("reconciliations", "filing_status", FilingStatus, "ck_reconciliations_filing_status"),
    ("field_checks", "status", FieldCheckStatus, "ck_field_checks_status"),
    ("assignments", "queue", Queue, "ck_assignments_queue"),
    ("assignments", "decision", Decision, "ck_assignments_decision"),
    ("pipeline_events", "status", EventStatus, "ck_pipeline_events_status"),
]

PACKET_CHILD_TABLES = (
    Document,
    StatementPage,
    Extraction,
    Reconciliation,
    FieldCheck,
    Assignment,
)


@dataclass
class Tree:
    email_id: int
    attachment_id: int
    packet_id: int
    parent_doc_id: int
    child_doc_id: int


def _email(message_id: str = "<m1@example.com>") -> Email:
    return Email(
        message_id=message_id,
        sender="filings@example.com",
        subject="10-K packet",
        received_at=datetime(2026, 12, 1, tzinfo=UTC),
        source=EmailSource.EML,
        raw_path="data/inbox/m1.eml",
    )


def _attachment(email: Email, sha256: str = "a" * 64) -> Attachment:
    return Attachment(
        email=email,
        filename="packet.pdf",
        sha256=sha256,
        mime="application/pdf",
        size_bytes=1024,
        path="data/attachments/packet.pdf",
        is_pdf=True,
    )


def _document(packet: Packet, doc_index: int, start: int = 1, end: int = 3, **kw: object) -> Document:
    return Document(
        packet=packet,
        doc_index=doc_index,
        start_page=start,
        end_page=end,
        path=f"data/docs/{doc_index}.pdf",
        split_method="rules",
        **kw,
    )


def _packet_tree(session: Session) -> Tree:
    """One email -> attachment -> packet -> parent + child document, each document with every child row."""
    email = _email()
    attachment = _attachment(email)
    packet = Packet(attachment=attachment, path="data/packets/p1.pdf", page_count=6)
    parent = _document(packet, 0, 1, 3)
    child = _document(packet, 1, 4, 6, parent=parent)
    for doc in (parent, child):
        doc.statement_pages.append(
            StatementPage(statement=Statement.INCOME, page_no=doc.start_page, score=0.9)
        )
        doc.extractions.append(
            Extraction(
                field="revenue",
                raw_text="391,035",
                value=391_035.0,
                multiplier=1_000_000.0,
                page_no=doc.start_page,
                bbox=[10.0, 20.0, 110.0, 32.5],
                method=ExtractionMethod.RULES,
                confidence=0.95,
            )
        )
        recon = Reconciliation(
            matched_cik="0000320193",
            match_score=0.98,
            entity_status=EntityStatus.MATCHED,
            filing_status=FilingStatus.VERIFIED,
        )
        recon.field_checks.append(
            FieldCheck(field="revenue", extracted_value=1.0, sec_value=1.0, status=FieldCheckStatus.MATCH)
        )
        doc.reconciliation = recon
        doc.assignments.append(Assignment(analyst_id="a1", queue=Queue.REVIEW, decision=Decision.APPROVED))
    packet.events.append(PipelineEvent(stage="split", status=EventStatus.OK, duration_ms=12))
    session.add_all([email, PipelineEvent(stage="worker", status=EventStatus.HEARTBEAT)])
    session.flush()
    return Tree(email.id, attachment.id, packet.id, parent.id, child.id)


def _count(session: Session, model: type) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def _table_sql(engine: Engine, table: str) -> str:
    with engine.connect() as conn:
        sql = conn.execute(
            text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = :t"), {"t": table}
        ).scalar_one()
    return str(sql)


def test_pipeline_indexes_exist(db_engine: Engine) -> None:
    insp = inspect(db_engine)
    expected = {
        "packets": ("ix_packets_status", ["status"]),
        "documents": ("ix_documents_packet_id", ["packet_id"]),
        "extractions": ("ix_extractions_document_id_field", ["document_id", "field"]),
        "assignments": ("ix_assignments_analyst_id_decision", ["analyst_id", "decision"]),
        "pipeline_events": ("ix_pipeline_events_packet_id_created_at", ["packet_id", "created_at"]),
    }
    for table, (name, columns) in expected.items():
        indexes = {i["name"]: i["column_names"] for i in insp.get_indexes(table)}
        assert indexes[name] == columns


@pytest.mark.parametrize(("table", "column", "enum_cls", "constraint"), ENUM_COLUMNS)
def test_enum_check_lists_exactly_the_enum_values(
    db_engine: Engine, table: str, column: str, enum_cls: type[StrEnum], constraint: str
) -> None:
    allowed = ", ".join(f"'{m.value}'" for m in enum_cls)
    assert f"CONSTRAINT {constraint} CHECK ({column} IN ({allowed}))" in _table_sql(db_engine, table)


@pytest.mark.parametrize(("table", "column", "enum_cls", "constraint"), ENUM_COLUMNS)
def test_check_constraint_rejects_invalid_value(
    db_engine: Engine, table: str, column: str, enum_cls: type[StrEnum], constraint: str
) -> None:
    with get_session(db_engine) as s:
        _packet_tree(s)
    with pytest.raises(IntegrityError, match="CHECK constraint failed"), get_session(db_engine) as s:
        s.execute(text(f"UPDATE {table} SET {column} = 'BOGUS'"))


def test_defaults_and_enum_round_trip(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with get_session(db_engine) as s:
        packet = s.get(Packet, tree.packet_id)
        assert packet is not None
        assert packet.status is PacketStatus.RECEIVED
        assert packet.current_stage is None and packet.error is None
        assert packet.created_at is not None and packet.updated_at is not None

        email = s.get(Email, tree.email_id)
        assert email is not None and email.source is EmailSource.EML

        attachment = s.get(Attachment, tree.attachment_id)
        assert attachment is not None and attachment.from_zip is False

        doc = s.get(Document, tree.parent_doc_id)
        assert doc is not None and doc.needs_review is False and doc.doc_type is None
        extraction = doc.extractions[0]
        assert extraction.method is ExtractionMethod.RULES
        assert extraction.bbox == [10.0, 20.0, 110.0, 32.5]
        assert extraction.created_at is not None
        assert doc.statement_pages[0].statement is Statement.INCOME
        assert doc.reconciliation is not None
        assert doc.reconciliation.filing_status is FilingStatus.VERIFIED
        assert doc.reconciliation.field_checks[0].status is FieldCheckStatus.MATCH
        assignment = doc.assignments[0]
        assert assignment.queue is Queue.REVIEW and assignment.decision is Decision.APPROVED
        assert assignment.assigned_at is not None


def test_extraction_multiplier_defaults_to_one_and_bbox_null(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
        s.add(Extraction(document_id=tree.parent_doc_id, field="assets", method=ExtractionMethod.LLM))
    with get_session(db_engine) as s:
        row = s.scalars(select(Extraction).where(Extraction.field == "assets")).one()
        assert row.multiplier == 1.0
        assert row.bbox is None
        raw = s.execute(text("SELECT bbox FROM extractions WHERE field = 'assets'")).scalar()
        assert raw is None  # SQL NULL, not the JSON text 'null'


def test_deleting_packet_cascades_to_all_stage_rows(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with get_session(db_engine) as s:
        assert all(_count(s, model) > 0 for model in PACKET_CHILD_TABLES)
        packet = s.get(Packet, tree.packet_id)
        s.delete(packet)
    with get_session(db_engine) as s:
        for model in PACKET_CHILD_TABLES:
            assert _count(s, model) == 0, model.__tablename__
        events = s.scalars(select(PipelineEvent)).all()
        assert [(e.packet_id, e.status) for e in events] == [(None, EventStatus.HEARTBEAT)]
        assert s.get(Email, tree.email_id) is not None
        assert s.get(Attachment, tree.attachment_id) is not None


def test_core_delete_of_packet_also_cascades(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with get_session(db_engine) as s:
        s.execute(delete(Packet).where(Packet.id == tree.packet_id))
    with get_session(db_engine) as s:
        assert _count(s, Document) == 0 and _count(s, FieldCheck) == 0


def test_deleting_email_cascades_down_to_documents(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with get_session(db_engine) as s:
        s.execute(delete(Email).where(Email.id == tree.email_id))
    with get_session(db_engine) as s:
        assert _count(s, Attachment) == 0 and _count(s, Packet) == 0 and _count(s, Document) == 0


def test_deleting_parent_document_sets_child_parent_to_null(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with get_session(db_engine) as s:
        parent = s.get(Document, tree.parent_doc_id)
        assert parent is not None
        # Load the children so the ORM sees them; it must still leave the SET NULL to the database.
        assert [c.id for c in parent.children] == [tree.child_doc_id]
        s.delete(parent)
    with get_session(db_engine) as s:
        child = s.get(Document, tree.child_doc_id)
        assert child is not None
        assert child.parent_document_id is None
        assert len(child.extractions) == 1  # the child's own rows are untouched
        assert _count(s, Extraction) == 1  # the parent's extraction went with it


def test_duplicate_message_id_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        s.add(_email())
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        s.add(_email())


def test_duplicate_sha256_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        s.add(_attachment(_email("<a@x>")))
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        s.add(_attachment(_email("<b@x>")))


def test_duplicate_doc_index_in_packet_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        packet = s.get(Packet, tree.packet_id)
        assert packet is not None
        s.add(_document(packet, 0))


def test_same_doc_index_in_another_packet_is_allowed(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        _packet_tree(s)
        other = Packet(attachment=_attachment(_email("<m2@x>"), sha256="b" * 64), path="p2.pdf", page_count=3)
        s.add(_document(other, 0))
    with get_session(db_engine) as s:
        assert _count(s, Packet) == 2


def test_second_packet_for_attachment_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        s.add(Packet(attachment_id=tree.attachment_id, path="dup.pdf", page_count=1))


def test_second_reconciliation_for_document_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        s.add(
            Reconciliation(
                document_id=tree.parent_doc_id,
                entity_status=EntityStatus.UNMATCHED,
                filing_status=FilingStatus.UNMATCHED_ENTITY,
            )
        )


def test_duplicate_field_check_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        _packet_tree(s)
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        recon_id = s.scalars(select(Reconciliation.id)).first()
        s.add(FieldCheck(reconciliation_id=recon_id, field="revenue", status=FieldCheckStatus.MISMATCH))


def test_duplicate_statement_page_is_rejected(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with pytest.raises(IntegrityError), get_session(db_engine) as s:
        s.add(StatementPage(document_id=tree.parent_doc_id, statement=Statement.INCOME, page_no=1, score=0.1))


@pytest.mark.parametrize(("start", "end"), [(0, 2), (3, 2)])
def test_document_page_range_check(db_engine: Engine, start: int, end: int) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
    with pytest.raises(IntegrityError, match="ck_documents_page_range"), get_session(db_engine) as s:
        packet = s.get(Packet, tree.packet_id)
        assert packet is not None
        s.add(_document(packet, 5, start, end))


def test_single_page_document_is_allowed(db_engine: Engine) -> None:
    with get_session(db_engine) as s:
        tree = _packet_tree(s)
        packet = s.get(Packet, tree.packet_id)
        assert packet is not None
        s.add(_document(packet, 5, 2, 2))
