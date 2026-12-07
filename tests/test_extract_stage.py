"""quorum.extract.stage.extract_document: rows in reconcile's input contract, re-runs and human corrections."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from extract_support import add_acme, filler_page, packet_document, save_pdf, tenk_pages
from quorum.config import Settings
from quorum.db.models import Document, Extraction, StatementPage
from quorum.db.status import ExtractionMethod, FieldCheckStatus, FilingStatus, Statement
from quorum.extract.schema import ALL_FIELDS
from quorum.extract.stage import extract_document
from quorum.paths import to_data_rel
from quorum.reconcile.entity import clear_name_cache
from quorum.reconcile.stage import latest_extractions, reconcile_document
from reconcile_support import add_document, add_extraction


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
