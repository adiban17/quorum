"""SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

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


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _enum_type(enum_cls: type[StrEnum], constraint_name: str) -> SAEnum:
    """VARCHAR column storing the enum's values, with a named CHECK listing them; loads back as the member."""
    return SAEnum(
        enum_cls,
        native_enum=False,
        create_constraint=True,
        values_callable=lambda members: [m.value for m in members],
        validate_strings=True,
        name=constraint_name,
    )


class Base(DeclarativeBase):
    pass


class Company(Base):
    __tablename__ = "companies"
    __table_args__ = (
        CheckConstraint("length(cik) = 10 AND cik NOT GLOB '*[^0-9]*'", name="ck_companies_cik_10_digits"),
    )

    cik: Mapped[str] = mapped_column(String(10), primary_key=True)
    ticker: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(255))
    sic: Mapped[str | None] = mapped_column(String(4))
    sic_description: Mapped[str | None] = mapped_column(String(255))
    sector: Mapped[str | None] = mapped_column(String(64))
    fiscal_year_end: Mapped[str | None] = mapped_column(String(4))  # "MMDD", as SEC reports it
    in_universe: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("0"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class SecFiling(Base):
    __tablename__ = "sec_filings"
    __table_args__ = (Index("ix_sec_filings_cik_form_report_date", "cik", "form", "report_date"),)

    accession: Mapped[str] = mapped_column(String(20), primary_key=True)  # 0000320193-24-000123
    cik: Mapped[str] = mapped_column(String(10), ForeignKey("companies.cik"))
    form: Mapped[str] = mapped_column(String(20))
    filing_date: Mapped[date] = mapped_column(Date)
    report_date: Mapped[date | None] = mapped_column(Date)
    primary_doc: Mapped[str] = mapped_column(String(255))


class XbrlFact(Base):
    __tablename__ = "xbrl_facts"
    __table_args__ = (Index("ix_xbrl_facts_cik_concept_accn_end", "cik", "concept", "accn", "end"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cik: Mapped[str] = mapped_column(String(10))
    taxonomy: Mapped[str] = mapped_column(String(32))
    concept: Mapped[str] = mapped_column(String(255))
    unit: Mapped[str] = mapped_column(String(64))
    start: Mapped[date | None] = mapped_column(Date)  # NULL for instant facts
    end: Mapped[date] = mapped_column(Date)
    val: Mapped[float] = mapped_column(Float)
    accn: Mapped[str] = mapped_column(String(20))
    fy: Mapped[int | None] = mapped_column(Integer)
    fp: Mapped[str | None] = mapped_column(String(4))
    form: Mapped[str | None] = mapped_column(String(20))
    filed: Mapped[date] = mapped_column(Date)


# SQLite treats NULLs as distinct in unique constraints, so COALESCE(start, '') makes instant
# facts (start IS NULL) collide too. Loaders replace a CIK's facts wholesale; this is the safety net.
Index(
    "uq_xbrl_facts_key",
    XbrlFact.cik,
    XbrlFact.concept,
    XbrlFact.unit,
    func.coalesce(XbrlFact.start, ""),
    XbrlFact.end,
    XbrlFact.accn,
    unique=True,
)


# --- Pipeline tables ------------------------------------------------------------------------------------
# Every FK is ON DELETE CASCADE (documents.parent_document_id is SET NULL), so a stage re-runs by deleting
# its own rows and rewriting them. Relationships use passive_deletes so the database does the deleting.

_CHILDREN = {"cascade": "all, delete-orphan", "passive_deletes": True}


class Email(Base):
    __tablename__ = "emails"
    __table_args__ = (UniqueConstraint("message_id", name="uq_emails_message_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    message_id: Mapped[str] = mapped_column(String(998))
    sender: Mapped[str] = mapped_column(String(320))
    subject: Mapped[str] = mapped_column(String(998))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source: Mapped[EmailSource] = mapped_column(_enum_type(EmailSource, "ck_emails_source"))
    raw_path: Mapped[str] = mapped_column(String(1024))

    attachments: Mapped[list[Attachment]] = relationship(back_populates="email", **_CHILDREN)


class Attachment(Base):
    __tablename__ = "attachments"
    __table_args__ = (UniqueConstraint("sha256", name="uq_attachments_sha256"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email_id: Mapped[int] = mapped_column(ForeignKey("emails.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(1024))
    sha256: Mapped[str] = mapped_column(String(64))
    mime: Mapped[str] = mapped_column(String(255))
    size_bytes: Mapped[int] = mapped_column(Integer)
    path: Mapped[str] = mapped_column(String(1024))
    is_pdf: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("0"))
    from_zip: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("0"))

    email: Mapped[Email] = relationship(back_populates="attachments")
    packet: Mapped[Packet | None] = relationship(back_populates="attachment", **_CHILDREN)


class Packet(Base):
    __tablename__ = "packets"
    __table_args__ = (
        UniqueConstraint("attachment_id", name="uq_packets_attachment_id"),
        Index("ix_packets_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    attachment_id: Mapped[int] = mapped_column(ForeignKey("attachments.id", ondelete="CASCADE"))
    path: Mapped[str] = mapped_column(String(1024))
    page_count: Mapped[int] = mapped_column(Integer)
    status: Mapped[PacketStatus] = mapped_column(
        _enum_type(PacketStatus, "ck_packets_status"),
        default=PacketStatus.RECEIVED,
        server_default=PacketStatus.RECEIVED.value,
    )
    current_stage: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    attachment: Mapped[Attachment] = relationship(back_populates="packet")
    documents: Mapped[list[Document]] = relationship(back_populates="packet", **_CHILDREN)
    events: Mapped[list[PipelineEvent]] = relationship(back_populates="packet", **_CHILDREN)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("packet_id", "doc_index", name="uq_documents_packet_doc_index"),
        CheckConstraint("start_page >= 1 AND end_page >= start_page", name="ck_documents_page_range"),
        Index("ix_documents_packet_id", "packet_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    packet_id: Mapped[int] = mapped_column(ForeignKey("packets.id", ondelete="CASCADE"))
    doc_index: Mapped[int] = mapped_column(Integer)
    start_page: Mapped[int] = mapped_column(Integer)  # 1-based, inclusive
    end_page: Mapped[int] = mapped_column(Integer)  # 1-based, inclusive
    path: Mapped[str] = mapped_column(String(1024))
    split_method: Mapped[str] = mapped_column(String(32))
    doc_type: Mapped[str | None] = mapped_column(String(32))
    doc_type_conf: Mapped[float | None] = mapped_column(Float)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("0"))
    parent_document_id: Mapped[int | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"))

    packet: Mapped[Packet] = relationship(back_populates="documents")
    parent: Mapped[Document | None] = relationship(back_populates="children", remote_side=[id])
    # passive_deletes="all": the database's SET NULL handles children; the ORM never touches them.
    children: Mapped[list[Document]] = relationship(back_populates="parent", passive_deletes="all")
    statement_pages: Mapped[list[StatementPage]] = relationship(back_populates="document", **_CHILDREN)
    extractions: Mapped[list[Extraction]] = relationship(back_populates="document", **_CHILDREN)
    reconciliation: Mapped[Reconciliation | None] = relationship(back_populates="document", **_CHILDREN)
    assignments: Mapped[list[Assignment]] = relationship(back_populates="document", **_CHILDREN)


class StatementPage(Base):
    __tablename__ = "statement_pages"
    __table_args__ = (
        UniqueConstraint("document_id", "statement", "page_no", name="uq_statement_pages_doc_statement_page"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    statement: Mapped[Statement] = mapped_column(_enum_type(Statement, "ck_statement_pages_statement"))
    page_no: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)

    document: Mapped[Document] = relationship(back_populates="statement_pages")


class Extraction(Base):
    __tablename__ = "extractions"
    __table_args__ = (Index("ix_extractions_document_id_field", "document_id", "field"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    field: Mapped[str] = mapped_column(String(64))
    raw_text: Mapped[str | None] = mapped_column(Text)
    value: Mapped[float | None] = mapped_column(Float)
    multiplier: Mapped[float] = mapped_column(Float, default=1.0, server_default=text("1.0"))
    page_no: Mapped[int | None] = mapped_column(Integer)
    bbox: Mapped[list[float] | None] = mapped_column(JSON(none_as_null=True))  # [x0, y0, x1, y1]
    method: Mapped[ExtractionMethod] = mapped_column(_enum_type(ExtractionMethod, "ck_extractions_method"))
    confidence: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    document: Mapped[Document] = relationship(back_populates="extractions")


class Reconciliation(Base):
    __tablename__ = "reconciliations"
    __table_args__ = (UniqueConstraint("document_id", name="uq_reconciliations_document_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    # Plain strings, not FKs: an SEC re-sync must never cascade into reconciliations.
    matched_cik: Mapped[str | None] = mapped_column(String(10))
    match_score: Mapped[float | None] = mapped_column(Float)
    matched_accession: Mapped[str | None] = mapped_column(String(20))
    entity_status: Mapped[EntityStatus] = mapped_column(
        _enum_type(EntityStatus, "ck_reconciliations_entity_status")
    )
    filing_status: Mapped[FilingStatus] = mapped_column(
        _enum_type(FilingStatus, "ck_reconciliations_filing_status")
    )
    reason: Mapped[str | None] = mapped_column(Text)

    document: Mapped[Document] = relationship(back_populates="reconciliation")
    field_checks: Mapped[list[FieldCheck]] = relationship(back_populates="reconciliation", **_CHILDREN)


class FieldCheck(Base):
    __tablename__ = "field_checks"
    __table_args__ = (
        UniqueConstraint("reconciliation_id", "field", name="uq_field_checks_reconciliation_field"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reconciliation_id: Mapped[int] = mapped_column(ForeignKey("reconciliations.id", ondelete="CASCADE"))
    field: Mapped[str] = mapped_column(String(64))
    extracted_value: Mapped[float | None] = mapped_column(Float)
    sec_value: Mapped[float | None] = mapped_column(Float)
    sec_concept: Mapped[str | None] = mapped_column(String(255))
    rel_diff: Mapped[float | None] = mapped_column(Float)
    status: Mapped[FieldCheckStatus] = mapped_column(_enum_type(FieldCheckStatus, "ck_field_checks_status"))

    reconciliation: Mapped[Reconciliation] = relationship(back_populates="field_checks")


class Assignment(Base):
    __tablename__ = "assignments"
    __table_args__ = (Index("ix_assignments_analyst_id_decision", "analyst_id", "decision"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    analyst_id: Mapped[str] = mapped_column(String(64))  # id column of config/analysts.csv
    reviewer_id: Mapped[str | None] = mapped_column(String(64))
    queue: Mapped[Queue] = mapped_column(_enum_type(Queue, "ck_assignments_queue"))
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    decision: Mapped[Decision | None] = mapped_column(_enum_type(Decision, "ck_assignments_decision"))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    note: Mapped[str | None] = mapped_column(Text)

    document: Mapped[Document] = relationship(back_populates="assignments")


class PipelineEvent(Base):
    __tablename__ = "pipeline_events"
    __table_args__ = (Index("ix_pipeline_events_packet_id_created_at", "packet_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # NULL for worker heartbeats, which belong to no packet.
    packet_id: Mapped[int | None] = mapped_column(ForeignKey("packets.id", ondelete="CASCADE"))
    stage: Mapped[str] = mapped_column(String(32))
    status: Mapped[EventStatus] = mapped_column(_enum_type(EventStatus, "ck_pipeline_events_status"))
    message: Mapped[str | None] = mapped_column(Text)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    packet: Mapped[Packet | None] = relationship(back_populates="events")
