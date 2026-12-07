"""Tests for quorum.sec.submissions. No network: SEC responses come from tests/fixtures."""

from __future__ import annotations

import json
from datetime import date

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from conftest import FIXTURES, RoutedGet
from quorum.db.models import Company, SecFiling
from quorum.sec.client import SecClient
from quorum.sec.submissions import (
    SUBMISSIONS_BASE,
    FilingRow,
    count_forms,
    has_enough,
    needs_overflow,
    parse_filing_rows,
    submissions_url,
    sync_submissions,
)

AAPL, BANK, THIN = "0000320193", "0000999001", "0000888001"


def _recent(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())["filings"]["recent"]


def _add_company(session: Session, cik: str, ticker: str) -> None:
    session.add(Company(cik=cik, ticker=ticker, name=ticker))
    session.flush()


def _filings(session: Session, cik: str) -> dict[str, SecFiling]:
    rows = session.scalars(select(SecFiling).where(SecFiling.cik == cik)).all()
    return {f.accession: f for f in rows}


# --------------------------------------------------------------------------- parsing


def test_submissions_url_pads_cik() -> None:
    assert submissions_url(320193) == "https://data.sec.gov/submissions/CIK0000320193.json"


def test_parse_zips_parallel_arrays_by_index() -> None:
    rows = parse_filing_rows(_recent("submissions_aapl.json"))

    assert len(rows) == 8
    assert rows[0] == FilingRow(
        "0000320193-24-000123", "10-K", date(2024, 11, 1), date(2024, 9, 28), "aapl-20240928.htm"
    )
    assert rows[4] == FilingRow(
        "0000320193-24-000069", "10-Q", date(2024, 5, 3), date(2024, 3, 30), "aapl-20240330.htm"
    )
    assert rows[7].form == "10-K/A"


def test_parse_blank_report_date_is_none() -> None:
    aapl = parse_filing_rows(_recent("submissions_aapl.json"))
    thin = parse_filing_rows(_recent("submissions_thin.json"))

    assert aapl[1].form == "8-K" and aapl[1].report_date is None
    assert thin[1].report_date is None  # whitespace-only


def test_parse_rejects_mismatched_arrays() -> None:
    block = _recent("submissions_aapl.json")
    block["form"] = block["form"][:-1]
    with pytest.raises(ValueError, match="different lengths"):
        parse_filing_rows(block)


def test_parse_empty_block() -> None:
    assert parse_filing_rows({}) == []


def test_count_forms_ignores_amendments() -> None:
    assert count_forms(parse_filing_rows(_recent("submissions_aapl.json"))) == (2, 2)


@pytest.mark.parametrize(
    ("ten_k", "ten_q", "expected"), [(2, 2, False), (1, 5, True), (5, 1, True), (0, 0, True), (3, 2, False)]
)
def test_needs_overflow(ten_k: int, ten_q: int, expected: bool) -> None:
    assert needs_overflow(ten_k, ten_q) is expected


@pytest.mark.parametrize(
    ("ten_k", "ten_q", "expected"), [(3, 3, True), (4, 9, True), (2, 9, False), (9, 2, False)]
)
def test_has_enough(ten_k: int, ten_q: int, expected: bool) -> None:
    assert has_enough(ten_k, ten_q) is expected


# --------------------------------------------------------------------------- sync_submissions


def test_sync_saves_company_fields_and_kept_forms(
    sec_client: SecClient, routed_get: RoutedGet, db_session: Session
) -> None:
    _add_company(db_session, AAPL, "AAPL")
    routed_get.add(submissions_url(AAPL), "submissions_aapl.json")

    result = sync_submissions(sec_client, db_session, "320193")

    apple = db_session.get(Company, AAPL)
    assert (apple.sic, apple.sic_description, apple.fiscal_year_end) == (
        "3571",
        "Electronic Computers",
        "0928",
    )

    filings = _filings(db_session, AAPL)
    assert sorted(f.form for f in filings.values()) == ["10-K", "10-K", "10-K/A", "10-Q", "10-Q", "8-K"]
    assert "0001140361-24-000001" not in filings  # Form 4 dropped
    assert filings["0000320193-24-000100"].report_date is None
    assert filings["0000320193-24-000123"].primary_doc == "aapl-20240928.htm"

    assert (result.filings_written, result.ten_k_count, result.ten_q_count, result.pages_fetched) == (
        6,
        2,
        2,
        0,
    )
    assert routed_get.calls == [submissions_url(AAPL)]  # enough 10-K and 10-Q: no overflow pages


def test_sync_is_idempotent(sec_client: SecClient, routed_get: RoutedGet, db_session: Session) -> None:
    _add_company(db_session, AAPL, "AAPL")
    routed_get.add(submissions_url(AAPL), "submissions_aapl.json")
    sync_submissions(sec_client, db_session, AAPL)
    _filings(db_session, AAPL)["0000320193-24-000123"].primary_doc = "edited.htm"
    db_session.flush()

    sync_submissions(sec_client, db_session, AAPL)
    db_session.expire_all()

    filings = _filings(db_session, AAPL)
    assert len(filings) == 6
    assert filings["0000320193-24-000123"].primary_doc == "aapl-20240928.htm"


def test_sync_fetches_overflow_pages_until_three_of_each(
    sec_client: SecClient, routed_get: RoutedGet, db_session: Session
) -> None:
    _add_company(db_session, BANK, "XYZ")
    routed_get.add(submissions_url(BANK), "submissions_bank.json")
    routed_get.add(SUBMISSIONS_BASE + "CIK0000999001-submissions-001.json", "submissions_bank_page1.json")
    routed_get.add(SUBMISSIONS_BASE + "CIK0000999001-submissions-002.json", "submissions_bank_page2.json")

    result = sync_submissions(sec_client, db_session, BANK)

    # recent: 0 10-K / 1 10-Q -> page 1: 1 / 3 -> page 2: 3 / 4, stop; page 3 is never requested
    assert routed_get.calls == [
        submissions_url(BANK),
        SUBMISSIONS_BASE + "CIK0000999001-submissions-001.json",
        SUBMISSIONS_BASE + "CIK0000999001-submissions-002.json",
    ]
    assert (result.ten_k_count, result.ten_q_count, result.pages_fetched) == (3, 4, 2)

    filings = _filings(db_session, BANK)
    assert len(filings) == result.filings_written == 8
    assert {f.form for f in filings.values()} == {"10-K", "10-Q", "8-K"}  # 424B2 / FWP dropped
    assert filings["0000999001-22-000040"].report_date == date(2021, 12, 31)


def test_sync_stops_when_overflow_pages_run_out(
    sec_client: SecClient, routed_get: RoutedGet, db_session: Session
) -> None:
    _add_company(db_session, THIN, "THIN")
    routed_get.add(submissions_url(THIN), "submissions_thin.json")
    routed_get.add(SUBMISSIONS_BASE + "CIK0000888001-submissions-001.json", "submissions_thin_page1.json")

    result = sync_submissions(sec_client, db_session, THIN)

    assert (result.ten_k_count, result.ten_q_count, result.pages_fetched) == (2, 1, 1)
    assert len(routed_get.calls) == 2
    thin = db_session.get(Company, THIN)
    assert (thin.sic, thin.sic_description, thin.fiscal_year_end) == (None, None, None)  # "" -> None


def test_sync_unknown_cik_raises_before_network(
    sec_client: SecClient, routed_get: RoutedGet, db_session: Session
) -> None:
    with pytest.raises(LookupError, match="load_registry"):
        sync_submissions(sec_client, db_session, AAPL)
    assert routed_get.calls == []
