"""Tests for quorum.route.assign: sector mapping, analyst files and route_document."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from quorum.config import PROJECT_ROOT, ConfigError, Settings
from quorum.db.models import Assignment, Document, Reconciliation
from quorum.db.status import Decision, EntityStatus, FilingStatus, Queue
from quorum.route.assign import (
    GENERAL,
    RoutingError,
    SicRange,
    load_analysts,
    load_sector_map,
    route_document,
    sector_for_sic,
)
from reconcile_support import add_company, add_document

REPO_SECTOR_MAP = PROJECT_ROOT / "config" / "sector_map.csv"
ANALYSTS = """\
id,name,sector,role,capacity
an02,Tech Two,Technology,analyst,20
an01,Tech One,Technology,analyst,20
an05,Fin One,Financials,analyst,20
an03,Health One,Healthcare,analyst,20
an11,Gen One,General,analyst,20
rv01,Rev One,All,reviewer,20
rv02,Rev Two,All,reviewer,20
"""
TECH = "0000320193"
BANK = "0000019617"
OTHER = "0001318605"
INSURER = "0000731766"


@pytest.fixture
def settings(sec_settings: Settings, tmp_path: Path) -> Settings:
    analysts = tmp_path / "analysts.csv"
    analysts.write_text(ANALYSTS)
    paths = sec_settings.paths.model_copy(update={"sector_map": REPO_SECTOR_MAP, "analysts_csv": analysts})
    return sec_settings.model_copy(update={"paths": paths})


@pytest.fixture
def db(db_session: Session) -> Session:
    add_company(db_session, TECH, "Apple Inc.", sic="3571", sector="Technology")
    add_company(db_session, BANK, "JPMorgan Chase & Co.", sic="6021", sector=None)  # SIC -> Financials
    add_company(db_session, OTHER, "Tesla, Inc.", sic="3711", sector=None)  # SIC -> General
    add_company(db_session, INSURER, "UnitedHealth Group", sic="6324", sector="Healthcare")  # sector beats SIC
    return db_session


def reconciled(
    db: Session,
    cik: str | None = TECH,
    filing: FilingStatus = FilingStatus.VERIFIED,
    entity: EntityStatus = EntityStatus.MATCHED,
    *,
    doc_type: str = "10-K",
    needs_review: bool = False,
) -> Document:
    document = add_document(db, doc_type, needs_review=needs_review)
    db.add(
        Reconciliation(
            document=document,
            matched_cik=cik,
            match_score=1.0,
            entity_status=entity,
            filing_status=filing,
        )
    )
    db.flush()
    return document


def route(db: Session, document: Document, settings: Settings) -> Assignment:
    assignment = route_document(db, document.id, settings)
    assert assignment is not None
    return assignment


# --- sector map -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sic", "sector"),
    [
        ("3571", "Technology"),
        ("3674", "Technology"),
        (7372, "Technology"),
        ("2834", "Healthcare"),
        ("3841", "Healthcare"),
        ("8062", "Healthcare"),
        ("6021", "Financials"),
        ("6324", "Financials"),
        ("1311", "Energy"),
        ("2911", "Energy"),
        ("4911", "Energy"),
        ("4991", "Energy"),
        ("2080", "Consumer"),
        ("5961", "Consumer"),
        ("3711", GENERAL),
        ("4992", GENERAL),
        (" 3571 ", "Technology"),
        (None, GENERAL),
        ("", GENERAL),
        ("abc", GENERAL),
    ],
)
def test_repository_sector_map(sic: str | int | None, sector: str) -> None:
    assert sector_for_sic(sic, load_sector_map(REPO_SECTOR_MAP)) == sector


def test_repository_sector_map_has_twelve_ranges() -> None:
    assert len(load_sector_map(REPO_SECTOR_MAP)) == 12


def test_sector_for_sic_loads_settings_map_by_default(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("quorum.route.assign.get_settings", lambda: settings)

    assert sector_for_sic("2834") == "Healthcare"


def test_first_matching_range_wins() -> None:
    ranges = [SicRange(6000, 6099, "Banks"), SicRange(6000, 6799, "Financials")]

    assert sector_for_sic("6021", ranges) == "Banks"
    assert sector_for_sic("6324", ranges) == "Financials"


def test_header_only_map_maps_everything_to_general(tmp_path: Path) -> None:
    path = tmp_path / "map.csv"
    path.write_text("sic_start,sic_end,sector\n")

    assert sector_for_sic("3571", load_sector_map(path)) == GENERAL


@pytest.mark.parametrize(
    "text",
    [
        "sic_start,sic_end,sector\n3579,3570,Technology\n",
        "sic_start,sic_end,sector\nx,3579,Technology\n",
        "sic_start,sic_end,sector\n3570,3579,\n",
        "start,end,sector\n3570,3579,Technology\n",
    ],
)
def test_bad_sector_map_raises(tmp_path: Path, text: str) -> None:
    path = tmp_path / "map.csv"
    path.write_text(text)

    with pytest.raises(ConfigError):
        load_sector_map(path)


def test_missing_files_raise_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_sector_map(tmp_path / "nope.csv")
    with pytest.raises(ConfigError, match="not found"):
        load_analysts(tmp_path / "nope.csv")


def test_repository_analysts_file_loads() -> None:
    people = load_analysts(PROJECT_ROOT / "config" / "analysts.csv")

    assert {p.role for p in people} == {"analyst", "reviewer"}
    assert any(p.sector == GENERAL and p.role == "analyst" for p in people)


# --- route_document -------------------------------------------------------------------------------------


def test_verified_matched_is_auto_cleared(db: Session, settings: Settings) -> None:
    assignment = route(db, reconciled(db), settings)

    assert (assignment.analyst_id, assignment.reviewer_id, assignment.queue) == ("an01", None, Queue.AUTO_CLEARED)
    assert assignment.decision is None


def test_least_loaded_analyst_with_id_tie_break(db: Session, settings: Settings) -> None:
    picks = [route(db, reconciled(db), settings).analyst_id for _ in range(4)]

    assert picks == ["an01", "an02", "an01", "an02"]


def test_decided_assignments_do_not_count_as_load(db: Session, settings: Settings) -> None:
    first = route(db, reconciled(db), settings)
    first.decision = Decision.APPROVED
    db.flush()

    assert route(db, reconciled(db), settings).analyst_id == "an01"


def test_sector_from_sic_when_company_sector_missing(db: Session, settings: Settings) -> None:
    assert route(db, reconciled(db, BANK), settings).analyst_id == "an05"
    assert route(db, reconciled(db, OTHER), settings).analyst_id == "an11"


def test_company_sector_beats_sic(db: Session, settings: Settings) -> None:
    assert route(db, reconciled(db, INSURER), settings).analyst_id == "an03"


def test_sector_without_analyst_falls_back_to_general(db: Session, settings: Settings) -> None:
    add_company(db, "0000034088", "Exxon Mobil", sic="2911", sector="Energy")

    assert route(db, reconciled(db, "0000034088"), settings).analyst_id == "an11"


def test_unmatched_entity_goes_to_general_for_review(db: Session, settings: Settings) -> None:
    document = reconciled(db, None, FilingStatus.UNMATCHED_ENTITY, EntityStatus.UNMATCHED)

    assignment = route(db, document, settings)

    assert (assignment.analyst_id, assignment.queue, assignment.reviewer_id) == ("an11", Queue.REVIEW, "rv01")


@pytest.mark.parametrize(
    "filing",
    [FilingStatus.MISMATCH, FilingStatus.PARTIAL, FilingStatus.NEEDS_REVIEW, FilingStatus.UNMATCHED_ENTITY],
)
def test_review_filing_statuses(db: Session, settings: Settings, filing: FilingStatus) -> None:
    assignment = route(db, reconciled(db, filing=filing), settings)

    assert (assignment.queue, assignment.reviewer_id, assignment.analyst_id) == (Queue.REVIEW, "rv01", "an01")


def test_needs_review_document_goes_to_review(db: Session, settings: Settings) -> None:
    assignment = route(db, reconciled(db, needs_review=True), settings)

    assert assignment.queue == Queue.REVIEW


def test_10q_not_applicable_matched_is_auto_cleared(db: Session, settings: Settings) -> None:
    document = reconciled(db, filing=FilingStatus.NOT_APPLICABLE, doc_type="10-Q")

    assert route(db, document, settings).queue == Queue.AUTO_CLEARED


@pytest.mark.parametrize("entity", [EntityStatus.NEEDS_REVIEW, EntityStatus.UNMATCHED])
def test_10q_with_entity_not_matched_goes_to_review(db: Session, settings: Settings, entity: EntityStatus) -> None:
    cik = None if entity == EntityStatus.UNMATCHED else TECH
    document = reconciled(db, cik, FilingStatus.NOT_APPLICABLE, entity, doc_type="10-Q")

    assignment = route(db, document, settings)

    assert assignment.queue == Queue.REVIEW
    assert assignment.analyst_id == ("an11" if entity == EntityStatus.UNMATCHED else "an01")


def test_reviewer_is_least_loaded(db: Session, settings: Settings) -> None:
    reviewers = [route(db, reconciled(db, filing=FilingStatus.MISMATCH), settings).reviewer_id for _ in range(3)]

    assert reviewers == ["rv01", "rv02", "rv01"]


def test_reroute_replaces_undecided_and_keeps_decided(db: Session, settings: Settings) -> None:
    document = reconciled(db, filing=FilingStatus.MISMATCH)
    decided = route(db, document, settings)
    decided.decision, decided.decided_at, decided.note = Decision.CORRECTED, datetime(2024, 11, 5, tzinfo=UTC), "ok"
    db.flush()

    route(db, document, settings)
    route(db, document, settings)

    rows = db.scalars(select(Assignment).where(Assignment.document_id == document.id).order_by(Assignment.id)).all()
    assert len(rows) == 2
    assert rows[0].id == decided.id
    assert (rows[0].decision, rows[0].note) == (Decision.CORRECTED, "ok")
    assert rows[1].decision is None


def test_reroute_does_not_count_own_old_assignment(db: Session, settings: Settings) -> None:
    document = reconciled(db)
    assert route(db, document, settings).analyst_id == "an01"

    assert route(db, document, settings).analyst_id == "an01"  # not pushed to an02 by its own old row


def test_document_without_reconciliation_is_not_routed(db: Session, settings: Settings) -> None:
    document = add_document(db, "EX-99.1")

    assert route_document(db, document.id, settings) is None
    assert db.scalars(select(Assignment)).all() == []


def test_unknown_document_raises(db: Session, settings: Settings) -> None:
    with pytest.raises(LookupError):
        route_document(db, 999, settings)


def test_no_general_analyst_raises(db: Session, settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "few.csv"
    path.write_text("id,name,sector,role,capacity\nan01,A,Technology,analyst,20\nrv01,R,All,reviewer,20\n")
    few = settings.model_copy(update={"paths": settings.paths.model_copy(update={"analysts_csv": path})})

    with pytest.raises(RoutingError, match="General"):
        route_document(db, reconciled(db, BANK).id, few)


def test_no_reviewer_raises(db: Session, settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "noreview.csv"
    path.write_text("id,name,sector,role,capacity\nan01,A,Technology,analyst,20\n")
    few = settings.model_copy(update={"paths": settings.paths.model_copy(update={"analysts_csv": path})})

    with pytest.raises(RoutingError, match="reviewer"):
        route_document(db, reconciled(db, filing=FilingStatus.MISMATCH).id, few)
