"""quorum.extract.stage.extract_document: rows in reconcile's input contract, re-runs and human corrections;
10-Q / 8-K documents get their cover fields only."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from extract_support import (
    CIK,
    PageSpec,
    add_acme,
    eightk_cover_page,
    filler_page,
    packet_document,
    save_pdf,
    tenk_pages,
    tenq_cover_page,
    text_page,
)
from quorum.config import Settings
from quorum.db.models import Document, Extraction, StatementPage
from quorum.db.status import EntityStatus, ExtractionMethod, FieldCheckStatus, FilingStatus, Statement
from quorum.extract.schema import ALL_FIELDS, COVER_FIELDS
from quorum.extract.stage import extract_document
from quorum.paths import to_data_rel
from quorum.reconcile.entity import clear_name_cache
from quorum.reconcile.stage import latest_extractions, reconcile_document
from reconcile_support import add_document, add_extraction, add_filing

TENQ_ACCESSION = "0000320193-24-000081"


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    clear_name_cache()
    yield
    clear_name_cache()


@pytest.fixture
def db(db_session: Session) -> Session:
    add_acme(db_session)
    return db_session


def _extractions(db: Session, document: Document) -> list[Extraction]:
    return list(db.scalars(select(Extraction).where(Extraction.document_id == document.id).order_by(Extraction.id)))


def test_round_trip_into_reconcile(db: Session, sec_settings: Settings) -> None:
    document = packet_document(db, sec_settings)
    result = extract_document(db, document.id, sec_settings)
    assert result is not None and len(result.found()) == len(ALL_FIELDS)

    reconciliation = reconcile_document(db, document.id, sec_settings)
    assert reconciliation is not None
    assert reconciliation.filing_status == FilingStatus.VERIFIED
    assert [c.status for c in reconciliation.field_checks] == [FieldCheckStatus.MATCH] * 6
    assert reconciliation.matched_accession == "0000320193-24-000123"


def test_rows_follow_the_contract(db: Session, sec_settings: Settings) -> None:
    document = packet_document(db, sec_settings)
    extract_document(db, document.id, sec_settings)
    latest = latest_extractions(db, document.id)
    assert set(latest) == set(ALL_FIELDS)
    assert latest["company_name"].raw_text == "ACME CORPORATION" and latest["company_name"].value is None
    assert latest["form_type"].raw_text == "10-K"
    assert latest["period_end"].raw_text == "2024-09-28"
    revenue = latest["revenue"]
    assert revenue.value == 391_035e6 and revenue.raw_text == "391,035" and revenue.multiplier == 1e6
    assert revenue.page_no == 5  # document page, not packet page 7
    assert revenue.bbox is not None and len(revenue.bbox) == 4
    assert revenue.method == ExtractionMethod.RULES and revenue.confidence == 0.95
    pages = db.execute(
        select(StatementPage.statement, StatementPage.page_no)
        .where(StatementPage.document_id == document.id)
        .order_by(StatementPage.page_no)
    ).all()
    assert pages == [(Statement.INCOME, 5), (Statement.BALANCE, 6), (Statement.BALANCE, 7), (Statement.CASH_FLOW, 8)]


def test_rerun_replaces_own_rows(db: Session, sec_settings: Settings) -> None:
    document = packet_document(db, sec_settings)
    extract_document(db, document.id, sec_settings)
    extract_document(db, document.id, sec_settings)
    rows = _extractions(db, document)
    assert sorted(e.field for e in rows) == sorted(ALL_FIELDS)  # replaced, not duplicated
    count = db.scalar(select(func.count(StatementPage.id)).where(StatementPage.document_id == document.id))
    assert count == 4


def test_human_correction_survives_and_wins(db: Session, sec_settings: Settings) -> None:
    document = packet_document(db, sec_settings)
    extract_document(db, document.id, sec_settings)
    add_extraction(db, document, "revenue", value=1.0, method=ExtractionMethod.HUMAN)
    extract_document(db, document.id, sec_settings)

    revenue_rows = [e for e in _extractions(db, document) if e.field == "revenue"]
    assert [e.method for e in revenue_rows] == [ExtractionMethod.HUMAN]
    assert latest_extractions(db, document.id)["revenue"].value == 1.0
    reconciliation = reconcile_document(db, document.id, sec_settings)
    assert reconciliation is not None
    statuses = {c.field: c.status for c in reconciliation.field_checks}
    assert statuses["revenue"] == FieldCheckStatus.MISMATCH and statuses["net_income"] == FieldCheckStatus.MATCH


def test_missing_fields_stored_as_null(db: Session, sec_settings: Settings) -> None:
    pages = [filler_page(), *tenk_pages()[:5]]  # cover .. income statement only
    path = save_pdf(Path(sec_settings.paths.data_dir) / "inbox" / "2" / "scan.pdf", pages)
    document = add_document(db, "10-K")
    document.packet.path = to_data_rel(path, sec_settings)
    document.start_page, document.end_page = 2, len(pages)
    db.flush()
    extract_document(db, document.id, sec_settings)
    latest = latest_extractions(db, document.id)
    assert latest["total_assets"].value is None and latest["total_assets"].page_no is None
    assert latest["total_assets"].confidence is None and latest["total_assets"].method == ExtractionMethod.RULES
    assert latest["revenue"].value == 391_035e6


def test_not_a_10k_clears_rows_and_returns_none(db: Session, sec_settings: Settings) -> None:
    document = packet_document(db, sec_settings)
    extract_document(db, document.id, sec_settings)
    document.doc_type = "EX-21"
    db.flush()
    assert extract_document(db, document.id, sec_settings) is None
    assert _extractions(db, document) == []
    assert db.scalar(select(func.count(StatementPage.id)).where(StatementPage.document_id == document.id)) == 0


def test_unknown_document_raises(db_session: Session, sec_settings: Settings) -> None:
    with pytest.raises(LookupError):
        extract_document(db_session, 999, sec_settings)


# --------------------------------------------------------------------------- 10-Q / 8-K: cover fields only


def _cover_document(db: Session, settings: Settings, doc_type: str, pages: list[PageSpec]) -> Document:
    """A doc_type document on packet pages 2.. (page 1 is filler), so page_no must come back document-relative."""
    all_pages = [filler_page(), *pages]
    path = save_pdf(Path(settings.paths.data_dir) / "inbox" / doc_type / "1_scan.pdf", all_pages)
    document = add_document(db, doc_type)
    document.packet.path = to_data_rel(path, settings)
    document.packet.page_count = len(all_pages)
    document.start_page, document.end_page = 2, len(all_pages)
    db.flush()
    return document


def _statement_page_count(db: Session, document: Document) -> int:
    return db.scalar(select(func.count(StatementPage.id)).where(StatementPage.document_id == document.id)) or 0


def test_10q_gets_cover_rows_only(db: Session, sec_settings: Settings) -> None:
    pages = [tenq_cover_page("Acme Corporation", "June 29, 2024"), *tenk_pages()[4:8]]  # statements inside
    document = _cover_document(db, sec_settings, "10-Q", pages)
    result = extract_document(db, document.id, sec_settings)

    assert result is not None and result.cover_only and result.statements == {}
    assert result.found() == list(COVER_FIELDS)
    rows = _extractions(db, document)
    assert sorted(e.field for e in rows) == sorted(COVER_FIELDS)  # no figures, not even NULL rows
    latest = latest_extractions(db, document.id)
    assert latest["company_name"].raw_text == "Acme Corporation" and latest["company_name"].confidence == 0.95
    assert latest["form_type"].raw_text == "10-Q"
    assert latest["period_end"].raw_text == "2024-06-29"
    assert latest["company_name"].page_no == 1  # document page, not packet page 2
    assert all(e.method == ExtractionMethod.RULES for e in rows)
    assert _statement_page_count(db, document) == 0


def test_8k_gets_company_and_form_but_no_period(db: Session, sec_settings: Settings) -> None:
    document = _cover_document(db, sec_settings, "8-K", [eightk_cover_page("Acme Corporation"), text_page("Item")])
    result = extract_document(db, document.id, sec_settings)
    assert result is not None and result.cover_only
    latest = latest_extractions(db, document.id)
    assert set(latest) == set(COVER_FIELDS)
    assert latest["company_name"].raw_text == "Acme Corporation"
    assert latest["form_type"].raw_text == "8-K"
    assert latest["period_end"].raw_text is None and latest["period_end"].page_no is None


def test_cover_rerun_replaces_rows_and_human_wins(db: Session, sec_settings: Settings) -> None:
    document = _cover_document(db, sec_settings, "10-Q", [tenq_cover_page("Acme Corporation")])
    extract_document(db, document.id, sec_settings)
    add_extraction(db, document, "company_name", raw_text="Acme Corp (fixed)", method=ExtractionMethod.HUMAN)
    extract_document(db, document.id, sec_settings)

    rows = _extractions(db, document)
    assert sorted(e.field for e in rows) == sorted(COVER_FIELDS)  # replaced, not duplicated
    assert [e.method for e in rows if e.field == "company_name"] == [ExtractionMethod.HUMAN]
    assert latest_extractions(db, document.id)["company_name"].raw_text == "Acme Corp (fixed)"


def test_10k_turned_10q_loses_its_figures_and_statement_pages(db: Session, sec_settings: Settings) -> None:
    document = packet_document(db, sec_settings)
    extract_document(db, document.id, sec_settings)
    document.doc_type = "10-Q"
    db.flush()
    result = extract_document(db, document.id, sec_settings)
    assert result is not None and result.cover_only
    assert sorted(e.field for e in _extractions(db, document)) == sorted(COVER_FIELDS)
    assert _statement_page_count(db, document) == 0


def test_10q_cover_reconciles_with_the_entity_matched(db: Session, sec_settings: Settings) -> None:
    add_filing(db, TENQ_ACCESSION, CIK, "10-Q", date(2024, 6, 29), date(2024, 8, 2))
    document = _cover_document(db, sec_settings, "10-Q", [tenq_cover_page("Acme Corporation", "June 29, 2024")])
    unextracted = reconcile_document(db, document.id, sec_settings)
    assert unextracted is not None and unextracted.entity_status == EntityStatus.UNMATCHED  # before: no name

    extract_document(db, document.id, sec_settings)
    reconciliation = reconcile_document(db, document.id, sec_settings)
    assert reconciliation is not None
    assert reconciliation.entity_status == EntityStatus.MATCHED and reconciliation.matched_cik == CIK
    assert reconciliation.matched_accession == TENQ_ACCESSION
    assert reconciliation.filing_status == FilingStatus.NOT_APPLICABLE and reconciliation.field_checks == []
