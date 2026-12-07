"""Tests for quorum.reconcile.entity: name normalisation, fuzzy entity matching and filing lookup."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date

import pytest
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.status import EntityStatus
from quorum.reconcile.entity import STOP_WORDS, clear_name_cache, find_filing, match_entity, normalise_name
from reconcile_support import add_company, add_filing

APPLE = "0000320193"
MSFT = "0000789019"
EXXON = "0000034088"


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    clear_name_cache()
    yield
    clear_name_cache()


@pytest.fixture
def registry(db_session: Session) -> Session:
    add_company(db_session, APPLE, "Apple Inc.")
    add_company(db_session, MSFT, "MICROSOFT CORP")
    add_company(db_session, EXXON, "Exxon Mobil Corporation")
    return db_session


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Apple Inc.", "apple"),
        ("The Coca-Cola Company", "coca cola"),
        ("JPMorgan Chase & Co.", "jpmorgan chase"),
        ("  Berkshire   Hathaway   Inc ", "berkshire hathaway"),
        ("ALPHABET INC.", "alphabet"),
        ("Johnson & Johnson", "johnson johnson"),
        ("Holdings Group Ltd. PLC", ""),
        ("OCCIDENTAL PETROLEUM CORP /DE/", "occidental petroleum"),
        ("Occidental Petroleum Corporation", "occidental petroleum"),
        ("NIKE, Inc.", "nike"),
        ("MARRIOTT INTERNATIONAL INC /MD/", "marriott international"),
        ("NEWMONT Corp /DE/", "newmont"),
        ("Sirius XM Holdings Inc. /NEW/", "sirius xm"),
        ("BANK OF NEW YORK MELLON CORP /NY/", "bank of new york mellon"),
        ("PPL Corp /PA/", "ppl"),
        ("Example Mining Corp/nv/", "example mining"),
        ("Example Mining Corp/nv", "example mining nv"),  # no closing slash: not a tag
        ("NOVO NORDISK A/S", "novo nordisk a s"),  # one letter between slashes: not a tag
        ("Alpha /ABCDEFG/ Beta", "alpha abcdefg beta"),  # seven letters: not a tag
        ("Smith/Johnson Partners", "smith johnson partners"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalise_name(raw: str | None, expected: str) -> None:
    assert normalise_name(raw) == expected


def test_sec_state_tag_does_not_change_the_match() -> None:
    assert normalise_name("OCCIDENTAL PETROLEUM CORP /DE/") == normalise_name("Occidental Petroleum Corporation")


def _normalise_without_tag_step(name: str) -> str:
    """normalise_name as it was before SEC tags were stripped."""
    words = re.sub(r"[\W_]+", " ", name.casefold()).split()
    return " ".join(w for w in words if w not in STOP_WORDS)


@pytest.mark.parametrize(
    "name",
    [
        "Apple Inc.",
        "The Coca-Cola Company",
        "JPMorgan Chase & Co.",
        "NIKE, Inc.",
        "NOVO NORDISK A/S",
        "Smith/Johnson Partners",
        "Example Mining Corp/nv",
        "  Berkshire   Hathaway   Inc ",
        "Exxon_Mobil Corporation",
    ],
)
def test_names_without_tags_normalise_as_before(name: str) -> None:
    assert normalise_name(name) == _normalise_without_tag_step(name)


def test_tagged_registry_name_is_matched(db_session: Session, sec_settings: Settings) -> None:
    add_company(db_session, "0000797468", "OCCIDENTAL PETROLEUM CORP /DE/")
    add_company(db_session, "0001101239", "SIRIUS XM HOLDINGS INC. /NEW/")

    oxy = match_entity(db_session, "Occidental Petroleum Corporation", sec_settings)
    siri = match_entity(db_session, "Sirius XM Holdings Inc.", sec_settings)

    assert oxy[0] == "0000797468" and oxy[1] >= 92 and oxy[2] == EntityStatus.MATCHED
    assert siri[0] == "0001101239" and siri[2] == EntityStatus.MATCHED


def test_exact_name_is_matched(registry: Session, sec_settings: Settings) -> None:
    cik, score, status = match_entity(registry, "Apple Inc", sec_settings)

    assert (cik, score, status) == (APPLE, 100.0, EntityStatus.MATCHED)


def test_close_name_above_match_threshold_is_matched(registry: Session, sec_settings: Settings) -> None:
    cik, score, status = match_entity(registry, "Exxon Mobile Corp", sec_settings)  # ~95.7

    assert cik == EXXON
    assert 92 <= score < 100
    assert status == EntityStatus.MATCHED


def test_fuzzy_name_needs_review(registry: Session, sec_settings: Settings) -> None:
    cik, score, status = match_entity(registry, "Microsfot Corporation", sec_settings)  # ~88.9

    assert cik == MSFT
    assert 80 <= score < 92
    assert status == EntityStatus.NEEDS_REVIEW


def test_unrelated_name_is_unmatched_without_cik(registry: Session, sec_settings: Settings) -> None:
    cik, score, status = match_entity(registry, "Banana Republic", sec_settings)

    assert cik is None
    assert score < 80
    assert status == EntityStatus.UNMATCHED


@pytest.mark.parametrize("name", ["", None, "Inc."])
def test_empty_name_is_unmatched(registry: Session, sec_settings: Settings, name: str | None) -> None:
    assert match_entity(registry, name, sec_settings) == (None, 0.0, EntityStatus.UNMATCHED)


def test_empty_registry_is_unmatched(db_session: Session, sec_settings: Settings) -> None:
    assert match_entity(db_session, "Apple Inc.", sec_settings) == (None, 0.0, EntityStatus.UNMATCHED)


def test_thresholds_come_from_settings(registry: Session, sec_settings: Settings) -> None:
    strict = sec_settings.model_copy(
        update={"reconcile": sec_settings.reconcile.model_copy(update={"review_threshold": 90})}
    )

    _, _, status = match_entity(registry, "Microsfot Corporation", strict)

    assert status == EntityStatus.UNMATCHED


def test_tie_prefers_universe_company(db_session: Session, sec_settings: Settings) -> None:
    add_company(db_session, "0000000001", "Acme Corp", in_universe=False)
    add_company(db_session, "0000000002", "Acme Inc", in_universe=True)

    cik, score, _ = match_entity(db_session, "ACME", sec_settings)

    assert (cik, score) == ("0000000002", 100.0)


def test_cache_sees_new_companies(registry: Session, sec_settings: Settings) -> None:
    assert match_entity(registry, "Nvidia Corporation", sec_settings)[2] == EntityStatus.UNMATCHED

    add_company(registry, "0001045810", "NVIDIA CORP")

    assert match_entity(registry, "Nvidia Corporation", sec_settings)[:1] == ("0001045810",)


# --- find_filing ----------------------------------------------------------------------------------------


def test_filing_found_within_tolerance(registry: Session, sec_settings: Settings) -> None:
    add_filing(registry, "0000320193-24-000123", APPLE, "10-K", date(2024, 9, 28))

    assert find_filing(registry, APPLE, "10-K", date(2024, 9, 30), sec_settings) == "0000320193-24-000123"
    assert find_filing(registry, APPLE, "10-K", date(2024, 10, 1), sec_settings) == "0000320193-24-000123"


def test_filing_outside_tolerance_is_not_found(registry: Session, sec_settings: Settings) -> None:
    add_filing(registry, "0000320193-24-000123", APPLE, "10-K", date(2024, 9, 28))

    assert find_filing(registry, APPLE, "10-K", date(2024, 10, 2), sec_settings) is None
    assert find_filing(registry, APPLE, "10-K", date(2024, 9, 24), sec_settings) is None


def test_filing_must_have_exact_form_and_cik(registry: Session, sec_settings: Settings) -> None:
    add_filing(registry, "0000320193-24-000124", APPLE, "10-K/A", date(2024, 9, 28))
    add_filing(registry, "0000789019-24-000001", MSFT, "10-K", date(2024, 9, 28))

    assert find_filing(registry, APPLE, "10-K", date(2024, 9, 28), sec_settings) is None


def test_nearest_filing_wins_then_newest_filing_date(registry: Session, sec_settings: Settings) -> None:
    add_filing(registry, "0000320193-24-000001", APPLE, "10-Q", date(2024, 6, 27), date(2024, 8, 1))
    add_filing(registry, "0000320193-24-000002", APPLE, "10-Q", date(2024, 6, 29), date(2024, 8, 2))
    add_filing(registry, "0000320193-24-000003", APPLE, "10-Q", date(2024, 6, 29), date(2024, 8, 9))

    assert find_filing(registry, APPLE, "10-Q", date(2024, 6, 29), sec_settings) == "0000320193-24-000003"


def test_missing_period_end_or_report_date_finds_nothing(registry: Session, sec_settings: Settings) -> None:
    add_filing(registry, "0000320193-24-000009", APPLE, "8-K", None)

    assert find_filing(registry, APPLE, "8-K", None, sec_settings) is None
    assert find_filing(registry, APPLE, "8-K", date(2024, 1, 1), sec_settings) is None
