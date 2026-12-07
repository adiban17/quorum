"""SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(UTC)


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
