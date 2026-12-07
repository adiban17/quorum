"""Row builders for reconciliation and routing tests (tmp DBs only)."""

from __future__ import annotations

import itertools
from datetime import UTC, date, datetime

from sqlalchemy.orm import Session

from quorum.db.models import (
    Attachment,
    Company,
    Document,
    Email,
    Extraction,
    Packet,
    SecFiling,
    XbrlFact,
)
from quorum.db.status import EmailSource, ExtractionMethod

_counter = itertools.count(1)


def add_company(
    session: Session,
    cik: str,
    name: str,
    *,
    ticker: str = "TCKR",
    sic: str | None = None,
    sector: str | None = None,
    in_universe: bool = True,
) -> Company:
    company = Company(cik=cik, ticker=ticker, name=name, sic=sic, sector=sector, in_universe=in_universe)
    session.add(company)
    session.flush()
    return company


def add_filing(
    session: Session,
    accession: str,
    cik: str,
    form: str,
    report_date: date | None,
    filing_date: date | None = None,
) -> SecFiling:
    filing = SecFiling(
        accession=accession,
        cik=cik,
        form=form,
        filing_date=filing_date or (report_date or date(2024, 1, 1)),
        report_date=report_date,
        primary_doc="doc.htm",
    )
    session.add(filing)
    session.flush()
    return filing


def add_fact(
    session: Session,
    cik: str,
    concept: str,
    val: float,
    end: date,
    accn: str,
    *,
    start: date | None = None,
    unit: str = "USD",
) -> XbrlFact:
    fact = XbrlFact(
        cik=cik,
        taxonomy="us-gaap",
        concept=concept,
        unit=unit,
        start=start,
        end=end,
        val=val,
        accn=accn,
        filed=end,
    )
    session.add(fact)
    session.flush()
    return fact


def add_document(
    session: Session,
    doc_type: str | None = "10-K",
    *,
    doc_type_conf: float | None = 0.95,
    needs_review: bool = False,
) -> Document:
    """A document in its own email/attachment/packet."""
    n = next(_counter)
    email = Email(
        message_id=f"<test-{n}@quorum.test>",
        sender="sender@example.com",
        subject=f"packet {n}",
        received_at=datetime(2024, 11, 1, tzinfo=UTC),
        source=EmailSource.EML,
        raw_path=f"inbox/{n}/raw.eml",
    )
    attachment = Attachment(
        email=email,
        filename="scan.pdf",
        sha256=f"{n:064x}",
        mime="application/pdf",
        size_bytes=100,
        path=f"inbox/{n}/1_scan.pdf",
        is_pdf=True,
    )
    packet = Packet(attachment=attachment, path=attachment.path, page_count=10)
    document = Document(
        packet=packet,
        doc_index=0,
        start_page=1,
        end_page=10,
        path=f"inbox/{n}/doc_0.pdf",
        split_method="test",
        doc_type=doc_type,
        doc_type_conf=doc_type_conf,
        needs_review=needs_review,
    )
    session.add(email)
    session.flush()
    return document


def add_extraction(
    session: Session,
    document: Document,
    field: str,
    *,
    value: float | None = None,
    raw_text: str | None = None,
    method: ExtractionMethod = ExtractionMethod.RULES,
    created_at: datetime | None = None,
) -> Extraction:
    extraction = Extraction(
        document=document,
        field=field,
        value=value,
        raw_text=raw_text,
        method=method,
        created_at=created_at or datetime(2024, 11, 1, 12, tzinfo=UTC),
    )
    session.add(extraction)
    session.flush()
    return extraction
