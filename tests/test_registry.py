"""Tests for quorum.sec.registry. No network: SEC responses come from tests/fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from conftest import FIXTURES, RoutedGet
from quorum.config import PROJECT_ROOT
from quorum.db.models import Company
from quorum.sec.client import SecClient
from quorum.sec.registry import (
    COMPANY_TICKERS_URL,
    UniverseError,
    load_registry,
    mark_universe,
    parse_company_tickers,
    read_universe_csv,
)

XYZ_CIK = "0000999001"


def _sample() -> dict:
    return json.loads((FIXTURES / "company_tickers_sample.json").read_text())


def _csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "companies.csv"
    path.write_text(text)
    return path


@pytest.fixture
def loaded(sec_client: SecClient, routed_get: RoutedGet, db_session: Session) -> dict[str, str]:
    routed_get.add(COMPANY_TICKERS_URL, "company_tickers_sample.json")
    return load_registry(sec_client, db_session).ticker_to_cik


# --------------------------------------------------------------------------- parsing


def test_parse_keeps_first_ticker_per_cik() -> None:
    parsed = parse_company_tickers(_sample())

    by_cik = {row["cik"]: row for row in parsed.companies}
    assert list(by_cik) == ["0000320193", "0000789019", "0001652044", XYZ_CIK, "0000019617"]
    assert by_cik["0001652044"]["ticker"] == "GOOGL"  # GOOG (key 4) is a later duplicate
    assert by_cik[XYZ_CIK]["ticker"] == "XYZ-PA"  # preferred share listed first
    assert by_cik["0000019617"] == {"cik": "0000019617", "ticker": "JPM", "name": "JPMORGAN CHASE & CO"}


def test_parse_maps_every_ticker() -> None:
    parsed = parse_company_tickers(_sample())

    assert parsed.ticker_to_cik == {
        "AAPL": "0000320193",
        "MSFT": "0000789019",
        "GOOGL": "0001652044",
        "GOOG": "0001652044",
        "XYZ-PA": XYZ_CIK,
        "XYZ": XYZ_CIK,
        "JPM": "0000019617",
    }


def test_parse_orders_keys_numerically() -> None:
    data = {
        "10": {"cik_str": 1, "ticker": "LATE", "title": "One"},
        "2": {"cik_str": 1, "ticker": "EARLY", "title": "One"},
    }
    assert parse_company_tickers(data).companies[0]["ticker"] == "EARLY"


# --------------------------------------------------------------------------- load_registry


def test_load_registry_writes_companies(
    loaded: dict[str, str], db_session: Session, routed_get: RoutedGet
) -> None:
    companies = db_session.scalars(select(Company).order_by(Company.cik)).all()

    assert [c.ticker for c in companies] == ["JPM", "AAPL", "MSFT", "XYZ-PA", "GOOGL"]
    assert all(c.in_universe is False for c in companies)
    assert routed_get.calls == [COMPANY_TICKERS_URL]
    assert loaded["XYZ"] == XYZ_CIK


def test_load_registry_rerun_keeps_enrichment(
    loaded: dict[str, str], sec_client: SecClient, db_session: Session
) -> None:
    apple = db_session.get(Company, "0000320193")
    apple.name, apple.sector, apple.sic, apple.in_universe = "stale", "Technology", "3571", True
    db_session.flush()

    load_registry(sec_client, db_session)
    db_session.expire_all()

    apple = db_session.get(Company, "0000320193")
    assert apple.name == "Apple Inc."
    assert (apple.sector, apple.sic, apple.in_universe) == ("Technology", "3571", True)


# --------------------------------------------------------------------------- universe


def test_mark_universe_resolves_through_full_ticker_map(
    loaded: dict[str, str], db_session: Session, tmp_path: Path
) -> None:
    csv_path = _csv(tmp_path, "ticker,sector\nAAPL,Technology\nXYZ,Financials\njpm,Financials\n")

    assert mark_universe(db_session, csv_path, loaded) == 3

    xyz = db_session.get(Company, XYZ_CIK)
    assert (xyz.in_universe, xyz.sector, xyz.ticker) == (True, "Financials", "XYZ")  # not XYZ-PA
    assert db_session.get(Company, "0000019617").ticker == "JPM"
    msft = db_session.get(Company, "0000789019")
    assert (msft.in_universe, msft.sector) == (False, None)


def test_mark_universe_resets_companies_dropped_from_csv(
    loaded: dict[str, str], db_session: Session, tmp_path: Path
) -> None:
    mark_universe(db_session, _csv(tmp_path, "ticker,sector\nAAPL,Technology\nMSFT,Technology\n"), loaded)
    mark_universe(db_session, _csv(tmp_path, "ticker,sector\nAAPL,Technology\n"), loaded)

    msft = db_session.get(Company, "0000789019")
    assert (msft.in_universe, msft.sector) == (False, None)
    assert db_session.get(Company, "0000320193").in_universe is True


def test_mark_universe_lists_all_missing_tickers_and_changes_nothing(
    loaded: dict[str, str], db_session: Session, tmp_path: Path
) -> None:
    mark_universe(db_session, _csv(tmp_path, "ticker,sector\nAAPL,Technology\n"), loaded)

    bad = _csv(tmp_path, "ticker,sector\nZZZ,Energy\nAAPL,Technology\nNOPE,Energy\n")
    with pytest.raises(UniverseError, match="Tickers not found in the SEC registry: NOPE, ZZZ"):
        mark_universe(db_session, bad, loaded)

    assert db_session.get(Company, "0000320193").in_universe is True


def test_mark_universe_rejects_two_tickers_for_one_company(
    loaded: dict[str, str], db_session: Session, tmp_path: Path
) -> None:
    csv_path = _csv(tmp_path, "ticker,sector\nGOOG,Technology\nGOOGL,Technology\n")
    with pytest.raises(UniverseError, match="GOOG/GOOGL"):
        mark_universe(db_session, csv_path, loaded)


def test_mark_universe_requires_loaded_companies(db_session: Session, tmp_path: Path) -> None:
    csv_path = _csv(tmp_path, "ticker,sector\nAAPL,Technology\n")
    with pytest.raises(UniverseError, match="not in the database: AAPL"):
        mark_universe(db_session, csv_path, {"AAPL": "0000320193"})


# --------------------------------------------------------------------------- CSV reading


def test_read_universe_csv_normalizes(tmp_path: Path) -> None:
    csv_path = _csv(tmp_path, "ticker,sector\n aapl , Technology \n")
    assert read_universe_csv(csv_path) == {"AAPL": "Technology"}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("symbol,sector\nAAPL,Technology\n", "header"),
        ("ticker,sector\nAAPL,\n", "line 2"),
        ("ticker,sector\nAAPL,Technology\naapl,Technology\n", "duplicate ticker AAPL"),
    ],
)
def test_read_universe_csv_rejects_bad_files(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(UniverseError, match=match):
        read_universe_csv(_csv(tmp_path, text))


def test_read_universe_csv_missing_file(tmp_path: Path) -> None:
    with pytest.raises(UniverseError, match="not found"):
        read_universe_csv(tmp_path / "nope.csv")


def test_repo_companies_csv_is_valid() -> None:
    universe = read_universe_csv(PROJECT_ROOT / "config" / "companies.csv")
    assert len(universe) == 40
    assert universe["JPM"] == "Financials"
