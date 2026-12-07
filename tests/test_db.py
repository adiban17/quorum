"""Tests for quorum.db: engine pragmas, table creation, constraints and session handling."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import Engine, inspect, select, text
from sqlalchemy.exc import IntegrityError

import quorum.db.session as db_session
from quorum.db.models import Company, SecFiling, XbrlFact
from quorum.db.session import get_session, init_db, make_engine

APPLE_CIK = "0000320193"


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    eng = make_engine(tmp_path / "nested" / "dir" / "quorum.db")
    init_db(eng)
    yield eng
    eng.dispose()


def _company(cik: str = APPLE_CIK) -> Company:
    return Company(cik=cik, ticker="AAPL", name="Apple Inc.", fiscal_year_end="0928")


def _fact(start: date | None, accn: str = "0000320193-24-000123") -> XbrlFact:
    return XbrlFact(
        cik=APPLE_CIK,
        taxonomy="us-gaap",
        concept="Assets",
        unit="USD",
        start=start,
        end=date(2024, 9, 28),
        val=364_980_000_000.0,
        accn=accn,
        fy=2024,
        fp="FY",
        form="10-K",
        filed=date(2024, 11, 1),
    )


def test_make_engine_creates_parent_folder(tmp_path: Path) -> None:
    db_path = tmp_path / "a" / "b" / "q.db"
    eng = make_engine(db_path)
    try:
        assert db_path.parent.is_dir()
    finally:
        eng.dispose()


ALL_TABLES = {
    "companies",
    "sec_filings",
    "xbrl_facts",
    "emails",
    "attachments",
    "packets",
    "documents",
    "statement_pages",
    "extractions",
    "reconciliations",
    "field_checks",
    "assignments",
    "pipeline_events",
}


def test_init_db_creates_all_tables(engine: Engine) -> None:
    assert set(inspect(engine).get_table_names()) == ALL_TABLES
    assert len(ALL_TABLES) == 13


def test_init_db_is_idempotent(engine: Engine) -> None:
    init_db(engine)
    assert set(inspect(engine).get_table_names()) == ALL_TABLES


def test_pragmas_are_set(engine: Engine) -> None:
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_indexes_exist(engine: Engine) -> None:
    insp = inspect(engine)
    filing_idx = {i["name"]: i for i in insp.get_indexes("sec_filings")}
    assert filing_idx["ix_sec_filings_cik_form_report_date"]["column_names"] == ["cik", "form", "report_date"]

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'xbrl_facts'")
        ).all()
    fact_sql = {name: sql for name, sql in rows}
    # The inspector skips expression indexes, so check the DDL SQLite stored.
    assert "ix_xbrl_facts_cik_concept_accn_end" in fact_sql
    unique_sql = fact_sql["uq_xbrl_facts_key"]
    assert unique_sql.startswith("CREATE UNIQUE INDEX")
    assert "coalesce(start, '')" in unique_sql


def test_company_defaults(engine: Engine) -> None:
    with get_session(engine) as s:
        s.add(Company(cik=APPLE_CIK, ticker="AAPL", name="Apple Inc."))
    with get_session(engine) as s:
        company = s.get(Company, APPLE_CIK)
        assert company is not None
        assert company.in_universe is False
        assert company.updated_at is not None
        assert company.sic is None and company.fiscal_year_end is None


@pytest.mark.parametrize("bad_cik", ["320193", "000032019A", "00003201930"])
def test_company_cik_must_be_10_digits(engine: Engine, bad_cik: str) -> None:
    with pytest.raises(IntegrityError), get_session(engine) as s:
        s.add(_company(bad_cik))


def test_filing_requires_known_company(engine: Engine) -> None:
    filing = SecFiling(
        accession="0000320193-24-000123",
        cik=APPLE_CIK,
        form="10-K",
        filing_date=date(2024, 11, 1),
        report_date=date(2024, 9, 28),
        primary_doc="aapl-20240928.htm",
    )
    with pytest.raises(IntegrityError), get_session(engine) as s:
        s.add(filing)


@pytest.mark.parametrize("start", [None, date(2023, 10, 1)])
def test_duplicate_fact_is_rejected(engine: Engine, start: date | None) -> None:
    with get_session(engine) as s:
        s.add(_fact(start))
    with pytest.raises(IntegrityError), get_session(engine) as s:
        s.add(_fact(start))


def test_instant_and_duration_facts_do_not_collide(engine: Engine) -> None:
    with get_session(engine) as s:
        s.add_all([_fact(None), _fact(date(2023, 10, 1)), _fact(None, accn="0000320193-25-000001")])
    with get_session(engine) as s:
        assert len(s.scalars(select(XbrlFact)).all()) == 3


def test_fact_allows_missing_fy_fp_form(engine: Engine) -> None:
    fact = _fact(None)
    fact.fy = fact.fp = fact.form = None
    with get_session(engine) as s:
        s.add(fact)


def test_get_session_rolls_back_on_error(engine: Engine) -> None:
    with pytest.raises(RuntimeError), get_session(engine) as s:
        s.add(_company())
        s.flush()
        raise RuntimeError("boom")
    with get_session(engine) as s:
        assert s.get(Company, APPLE_CIK) is None


def test_objects_usable_after_session_closes(engine: Engine) -> None:
    with get_session(engine) as s:
        company = _company()
        s.add(company)
    assert company.name == "Apple Inc."  # expire_on_commit=False: no DetachedInstanceError


def test_get_engine_uses_settings_db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Paths:
        db_path = tmp_path / "from_settings" / "q.db"

    class _Settings:
        paths = _Paths()

    monkeypatch.setattr(db_session, "get_settings", lambda: _Settings())

    eng = db_session.get_engine()
    try:
        assert eng.url.database == str(tmp_path / "from_settings" / "q.db")
        assert db_session.get_engine() is eng
    finally:
        eng.dispose()
