"""Tests for quorum.sec.facts. No network: companyfacts responses come from tests/fixtures."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from conftest import FIXTURES, RoutedGet
from quorum.config import PROJECT_ROOT, ConfigError
from quorum.db.models import XbrlFact
from quorum.sec.client import SecClient, SecHttpError
from quorum.sec.facts import (
    companyfacts_url,
    load_field_concept_map,
    load_field_concepts,
    parse_company_facts,
    sync_facts,
)

AAPL = "0000320193"
OTHER = "0000789019"
CONCEPTS = load_field_concepts(PROJECT_ROOT / "config" / "field_concepts.yaml")


def _fact(cik: str, concept: str = "Assets", accn: str = "0000000000-00-000001") -> XbrlFact:
    return XbrlFact(
        cik=cik,
        taxonomy="us-gaap",
        concept=concept,
        unit="USD",
        start=None,
        end=date(2020, 12, 31),
        val=1.0,
        accn=accn,
        fy=2020,
        fp="FY",
        form="10-K",
        filed=date(2021, 2, 1),
    )


def _facts(session: Session, cik: str) -> list[XbrlFact]:
    return list(session.scalars(select(XbrlFact).where(XbrlFact.cik == cik).order_by(XbrlFact.id)))


def _count(session: Session, cik: str) -> int:
    return session.scalar(select(func.count()).select_from(XbrlFact).where(XbrlFact.cik == cik))


# --------------------------------------------------------------------------- config


def test_load_field_concepts_from_repo_config() -> None:
    assert len(CONCEPTS) == 12
    assert {
        "Revenues",
        "Assets",
        "EarningsPerShareDiluted",
        "NetCashProvidedByUsedInOperatingActivities",
    } <= CONCEPTS


@pytest.mark.parametrize(
    "text",
    [
        "fields: {}\n",
        "other: 1\n",
        "fields:\n  revenue:\n    unit: USD\n",
        "fields:\n  revenue:\n    concepts: []\n",
    ],
)
def test_load_field_concepts_rejects_bad_files(tmp_path: Path, text: str) -> None:
    path = tmp_path / "fc.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load_field_concepts(path)


def test_load_field_concepts_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_field_concepts(tmp_path / "nope.yaml")


# --------------------------------------------------------------------------- parsing


def test_parse_keeps_only_configured_us_gaap_concepts() -> None:
    data = json.loads((FIXTURES / "companyfacts_sample.json").read_text())

    rows, found, duplicates = parse_company_facts(data, AAPL, CONCEPTS)

    assert found == 4  # AccountsPayableCurrent (not configured) and the dei section are ignored
    assert sorted({r["concept"] for r in rows}) == [
        "Assets",
        "EarningsPerShareDiluted",
        "NetIncomeLoss",
        "Revenues",
    ]
    assert len(rows) == 6
    assert duplicates == 1
    assert {r["taxonomy"] for r in rows} == {"us-gaap"}


# --------------------------------------------------------------------------- sync_facts


@pytest.fixture
def sample_route(routed_get: RoutedGet) -> RoutedGet:
    routed_get.add(companyfacts_url(AAPL), "companyfacts_sample.json")
    return routed_get


@pytest.mark.usefixtures("sample_route")
def test_sync_stores_rows_with_missing_start_fy_fp(sec_client: SecClient, db_session: Session) -> None:
    result = sync_facts(sec_client, db_session, 320193)

    assert (result.cik, result.concepts_found, result.facts_written, result.duplicates_dropped) == (
        AAPL,
        4,
        6,
        1,
    )
    facts = _facts(db_session, AAPL)
    assert len(facts) == 6

    assets = [f for f in facts if f.concept == "Assets"]
    assert len(assets) == 2  # same period reported in two filings
    assert all(f.start is None and f.end == date(2023, 9, 30) for f in assets)

    eps = next(f for f in facts if f.concept == "EarningsPerShareDiluted")
    assert (eps.unit, eps.val, eps.fy, eps.fp, eps.form) == ("USD/shares", 6.08, None, None, "10-K")

    revenue = next(f for f in facts if f.concept == "Revenues" and f.fy == 2024)
    assert (revenue.start, revenue.end, revenue.val) == (date(2023, 10, 1), date(2024, 9, 28), 391035000000.0)
    assert isinstance(revenue.val, float)
    assert revenue.filed == date(2024, 11, 1)


@pytest.mark.usefixtures("sample_route")
def test_sync_is_idempotent(sec_client: SecClient, db_session: Session) -> None:
    sync_facts(sec_client, db_session, AAPL)
    first = [(f.concept, f.unit, f.start, f.end, f.accn) for f in _facts(db_session, AAPL)]

    sync_facts(sec_client, db_session, AAPL)
    second = [(f.concept, f.unit, f.start, f.end, f.accn) for f in _facts(db_session, AAPL)]

    assert sorted(first, key=str) == sorted(second, key=str)
    assert _count(db_session, AAPL) == 6


@pytest.mark.usefixtures("sample_route")
def test_sync_replaces_stale_rows_for_that_cik_only(sec_client: SecClient, db_session: Session) -> None:
    db_session.add_all([_fact(AAPL, concept="Revenues"), _fact(OTHER)])
    db_session.flush()

    sync_facts(sec_client, db_session, AAPL)

    assert all(f.accn != "0000000000-00-000001" for f in _facts(db_session, AAPL))
    assert _count(db_session, AAPL) == 6
    assert _count(db_session, OTHER) == 1


def test_sync_with_no_configured_concepts_keeps_existing_rows(
    sec_client: SecClient, routed_get: RoutedGet, db_session: Session, caplog: pytest.LogCaptureFixture
) -> None:
    routed_get.add(companyfacts_url(AAPL), "companyfacts_no_configured.json")
    db_session.add(_fact(AAPL))
    db_session.flush()

    result = sync_facts(sec_client, db_session, AAPL)

    assert result.facts_written == 0
    assert _count(db_session, AAPL) == 1
    assert "existing facts kept" in caplog.text


def test_sync_fetch_failure_keeps_existing_rows(
    sec_client: SecClient, routed_get: RoutedGet, db_session: Session
) -> None:
    db_session.add(_fact(AAPL))  # no route registered: the fake network answers 404
    db_session.flush()

    with pytest.raises(SecHttpError):
        sync_facts(sec_client, db_session, AAPL)

    assert _count(db_session, AAPL) == 1
    assert routed_get.calls == [companyfacts_url(AAPL)]


def test_load_field_concept_map_keeps_fields_and_order() -> None:
    fields = load_field_concept_map(PROJECT_ROOT / "config" / "field_concepts.yaml")

    assert list(fields) == [
        "revenue",
        "net_income",
        "eps_diluted",
        "total_assets",
        "cash_and_equivalents",
        "operating_cash_flow",
    ]
    assert fields["revenue"][0] == "Revenues"
    assert fields["total_assets"] == ["Assets"]
