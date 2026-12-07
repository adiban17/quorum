"""Tests for quorum.reconcile.stage.reconcile_document."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Document, FieldCheck, Reconciliation
from quorum.db.status import EntityStatus, ExtractionMethod, FieldCheckStatus, FilingStatus
from quorum.reconcile.entity import clear_name_cache
from quorum.reconcile.stage import parse_period_end, reconcile_document
from reconcile_support import add_company, add_document, add_extraction, add_fact, add_filing

CIK = "0000320193"
ACCN_K = "0000320193-24-000123"
ACCN_Q = "0000320193-24-000081"
FY_END = date(2024, 9, 28)
FY_START = date(2023, 10, 1)

SEC = {
    "revenue": ("Revenues", 391_035e6),
    "net_income": ("NetIncomeLoss", 93_736e6),
    "eps_diluted": ("EarningsPerShareDiluted", 6.08),
    "total_assets": ("Assets", 364_980e6),
    "cash_and_equivalents": ("CashAndCashEquivalentsAtCarryingValue", 29_943e6),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities", 118_254e6),
}
INSTANT = {"total_assets", "cash_and_equivalents"}


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    clear_name_cache()
    yield
    clear_name_cache()


@pytest.fixture
def db(db_session: Session) -> Session:
    add_company(db_session, CIK, "Apple Inc.", sic="3571", sector="Technology")
    add_filing(db_session, ACCN_K, CIK, "10-K", FY_END, date(2024, 11, 1))
    add_filing(db_session, ACCN_Q, CIK, "10-Q", date(2024, 6, 29), date(2024, 8, 2))
    for field, (concept, val) in SEC.items():
        unit = "USD/shares" if field == "eps_diluted" else "USD"
        add_fact(db_session, CIK, concept, val, FY_END, ACCN_K, start=None if field in INSTANT else FY_START, unit=unit)
    return db_session


def tenk(
    db: Session,
    *,
    name: str = "Apple Inc.",
    period_end: str = "2024-09-28",
    skip: tuple[str, ...] = (),
    override: dict[str, float] | None = None,
    doc_type: str = "10-K",
    conf: float | None = 0.95,
) -> Document:
    document = add_document(db, doc_type, doc_type_conf=conf)
    add_extraction(db, document, "company_name", raw_text=name)
    add_extraction(db, document, "form_type", raw_text=doc_type)
    add_extraction(db, document, "period_end", raw_text=period_end)
    for field, (_, val) in SEC.items():
        if field not in skip:
            add_extraction(db, document, field, value=(override or {}).get(field, val))
    return document


def test_verified_10k(db: Session, sec_settings: Settings) -> None:
    document = tenk(db)

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None
    assert recon.entity_status == EntityStatus.MATCHED
    assert (recon.matched_cik, recon.match_score, recon.matched_accession) == (CIK, 1.0, ACCN_K)
    assert recon.filing_status == FilingStatus.VERIFIED
    assert recon.reason is None
    checks = {c.field: c for c in recon.field_checks}
    assert set(checks) == set(SEC)
    assert all(c.status == FieldCheckStatus.MATCH for c in checks.values())
    assert checks["revenue"].sec_concept == "Revenues"
    assert checks["revenue"].sec_value == 391_035e6
    assert checks["revenue"].rel_diff == 0.0


def test_mismatch_10k(db: Session, sec_settings: Settings) -> None:
    document = tenk(db, override={"revenue": 391_035e6 * 1.037})

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None and recon.filing_status == FilingStatus.MISMATCH
    check = next(c for c in recon.field_checks if c.field == "revenue")
    assert check.status == FieldCheckStatus.MISMATCH
    assert check.rel_diff == pytest.approx(0.037)
    assert "mismatch: revenue" in (recon.reason or "")


def test_partial_10k(db: Session, sec_settings: Settings) -> None:
    document = tenk(db, skip=("eps_diluted", "cash_and_equivalents"))

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None and recon.filing_status == FilingStatus.PARTIAL
    statuses = {c.field: c.status for c in recon.field_checks}
    assert statuses["eps_diluted"] == FieldCheckStatus.NOT_EXTRACTED
    assert "4/6 fields match" in (recon.reason or "")


def test_newest_extraction_wins_human_override(db: Session, sec_settings: Settings) -> None:
    document = tenk(db, override={"net_income": 1.0})
    assert reconcile_document(db, document.id, sec_settings).filing_status == FilingStatus.MISMATCH  # type: ignore[union-attr]

    add_extraction(
        db,
        document,
        "net_income",
        value=93_736e6,
        raw_text="corrected",
        method=ExtractionMethod.HUMAN,
        created_at=datetime(2024, 11, 2, tzinfo=UTC),
    )
    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None and recon.filing_status == FilingStatus.VERIFIED


def test_newest_company_name_wins(db: Session, sec_settings: Settings) -> None:
    document = tenk(db, name="Totally Unknown Widgets")
    add_extraction(db, document, "company_name", raw_text="APPLE INC", created_at=datetime(2024, 11, 3, tzinfo=UTC))

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None and recon.entity_status == EntityStatus.MATCHED


def test_period_end_off_by_days_uses_filing_report_date(db: Session, sec_settings: Settings) -> None:
    document = tenk(db, period_end="2024-09-30")

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None and recon.filing_status == FilingStatus.VERIFIED


def test_no_filing_is_unmatched_entity_without_field_checks(db: Session, sec_settings: Settings) -> None:
    document = tenk(db, period_end="2023-09-30")

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None
    assert recon.entity_status == EntityStatus.MATCHED
    assert recon.matched_accession is None
    assert recon.filing_status == FilingStatus.UNMATCHED_ENTITY
    assert recon.field_checks == []
    assert "no 10-K within 3 days of 2023-09-30" in (recon.reason or "")


@pytest.mark.parametrize("period_end", ["September 28, 2024", "2024-9-28", "2024-02-30"])
def test_bad_period_end_is_unmatched_entity(db: Session, sec_settings: Settings, period_end: str) -> None:
    recon = reconcile_document(db, tenk(db, period_end=period_end).id, sec_settings)

    assert recon is not None and recon.filing_status == FilingStatus.UNMATCHED_ENTITY
    assert "is not ISO" in (recon.reason or "")


def test_unmatched_name(db: Session, sec_settings: Settings) -> None:
    recon = reconcile_document(db, tenk(db, name="Banana Republic").id, sec_settings)

    assert recon is not None
    assert recon.entity_status == EntityStatus.UNMATCHED
    assert recon.matched_cik is None
    assert recon.filing_status == FilingStatus.UNMATCHED_ENTITY
    assert recon.match_score is not None and recon.match_score < 0.8


def test_low_doc_type_conf_needs_review(db: Session, sec_settings: Settings) -> None:
    recon = reconcile_document(db, tenk(db, conf=0.55).id, sec_settings)

    assert recon is not None and recon.filing_status == FilingStatus.NEEDS_REVIEW
    assert "doc_type_conf 0.55 < 0.6" in (recon.reason or "")
    assert len(recon.field_checks) == 6


@pytest.mark.parametrize(("doc_type", "accession"), [("10-Q", ACCN_Q), ("8-K", None)])
def test_10q_and_8k_get_entity_only_not_applicable(
    db: Session, sec_settings: Settings, doc_type: str, accession: str | None
) -> None:
    document = tenk(db, doc_type=doc_type, period_end="2024-06-29")

    recon = reconcile_document(db, document.id, sec_settings)

    assert recon is not None
    assert recon.entity_status == EntityStatus.MATCHED
    assert recon.matched_accession == accession
    assert recon.filing_status == FilingStatus.NOT_APPLICABLE
    assert recon.field_checks == []


@pytest.mark.parametrize("doc_type", ["EX-99.1", "ex-21", None, "10-K/A", "OTHER"])
def test_exhibits_and_other_types_return_none(db: Session, sec_settings: Settings, doc_type: str | None) -> None:
    document = add_document(db, doc_type)

    assert reconcile_document(db, document.id, sec_settings) is None
    assert db.scalar(select(func.count()).select_from(Reconciliation)) == 0


def test_rerun_replaces(db: Session, sec_settings: Settings) -> None:
    document = tenk(db)
    first = reconcile_document(db, document.id, sec_settings)
    assert first is not None and first.filing_status == FilingStatus.VERIFIED
    add_extraction(db, document, "revenue", value=1.0, created_at=datetime(2024, 11, 2, tzinfo=UTC))

    second = reconcile_document(db, document.id, sec_settings)

    assert second is not None and second is not first
    assert second.filing_status == FilingStatus.MISMATCH
    assert db.scalars(select(Reconciliation.filing_status)).all() == [FilingStatus.MISMATCH]
    rows = db.execute(select(FieldCheck.field, FieldCheck.status)).all()
    assert len(rows) == 6
    assert (("revenue", FieldCheckStatus.MISMATCH)) in [tuple(r) for r in rows]


def test_rerun_as_exhibit_clears_old_reconciliation(db: Session, sec_settings: Settings) -> None:
    document = tenk(db)
    reconcile_document(db, document.id, sec_settings)
    document.doc_type = "EX-99.1"

    assert reconcile_document(db, document.id, sec_settings) is None
    assert db.scalar(select(func.count()).select_from(Reconciliation)) == 0
    assert db.scalar(select(func.count()).select_from(FieldCheck)) == 0


def test_unknown_document_raises(db_session: Session, sec_settings: Settings) -> None:
    with pytest.raises(LookupError):
        reconcile_document(db_session, 999, sec_settings)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("2024-09-28", date(2024, 9, 28)), (" 2024-09-28 ", date(2024, 9, 28)), ("20240928", None), (None, None)],
)
def test_parse_period_end(raw: str | None, expected: date | None) -> None:
    assert parse_period_end(raw) == expected
