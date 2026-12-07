"""Tests for quorum.reconcile.facts_check: XBRL value lookup and tolerance comparison."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from quorum.config import ConfigError, Settings
from quorum.db.status import FieldCheckStatus
from quorum.reconcile.facts_check import CHECK_FIELDS, compare, load_field_specs, sec_value
from reconcile_support import add_company, add_fact

CIK = "0000320193"
ACCN = "0000320193-24-000123"
FY_END = date(2024, 9, 28)
FY_START = date(2023, 10, 1)  # 363 days
PRIOR_END = date(2023, 9, 30)
PRIOR_START = date(2022, 9, 25)


@pytest.fixture
def db(db_session: Session) -> Session:
    add_company(db_session, CIK, "Apple Inc.")
    return db_session


def test_field_specs_cover_every_checked_field(sec_settings: Settings) -> None:
    specs = load_field_specs(sec_settings.paths.field_concepts)

    assert set(CHECK_FIELDS) <= set(specs)
    assert specs["revenue"].concepts[0] == "Revenues"
    assert specs["eps_diluted"].unit == "USD/shares"
    assert specs["total_assets"].duration is False


def test_bad_field_specs_raise_config_error(tmp_path: Path) -> None:
    path = tmp_path / "fc.yaml"
    path.write_text("fields:\n  revenue: {unit: USD}\n")

    with pytest.raises(ConfigError, match="revenue"):
        load_field_specs(path)


def test_annual_value_for_10k(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Revenues", 391_035e6, FY_END, ACCN, start=FY_START)

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) == (391_035e6, "Revenues")


def test_prior_year_fact_with_same_accession_is_rejected(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Revenues", 383_285e6, PRIOR_END, ACCN, start=PRIOR_START)

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) is None

    add_fact(db, CIK, "Revenues", 391_035e6, FY_END, ACCN, start=FY_START)

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) == (391_035e6, "Revenues")


def test_other_accession_is_ignored(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Revenues", 391_035e6, FY_END, "0000320193-25-000001", start=FY_START)

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) is None


def test_quarterly_duration_is_rejected_for_10k(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Revenues", 94_930e6, FY_END, ACCN, start=date(2024, 6, 30))  # 90 days

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) is None
    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-Q", sec_settings) == (94_930e6, "Revenues")


@pytest.mark.parametrize(("days", "found"), [(329, False), (330, True), (380, True), (381, False)])
def test_annual_window_edges(db: Session, sec_settings: Settings, days: int, found: bool) -> None:
    start = date.fromordinal(FY_END.toordinal() - days)
    add_fact(db, CIK, "NetIncomeLoss", 1.0, FY_END, ACCN, start=start)

    result = sec_value(db, CIK, "net_income", ACCN, FY_END, "10-K", sec_settings)

    assert (result is not None) is found


def test_concept_priority_and_fallback(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "RevenueFromContractWithCustomerExcludingAssessedTax", 2.0, FY_END, ACCN, start=FY_START)

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) == (
        2.0,
        "RevenueFromContractWithCustomerExcludingAssessedTax",
    )

    add_fact(db, CIK, "Revenues", 1.0, FY_END, ACCN, start=FY_START)

    assert sec_value(db, CIK, "revenue", ACCN, FY_END, "10-K", sec_settings) == (1.0, "Revenues")


def test_wrong_unit_is_ignored(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "EarningsPerShareDiluted", 6.08, FY_END, ACCN, start=FY_START, unit="USD")

    assert sec_value(db, CIK, "eps_diluted", ACCN, FY_END, "10-K", sec_settings) is None

    add_fact(db, CIK, "EarningsPerShareDiluted", 6.08, FY_END, ACCN, start=FY_START, unit="USD/shares")

    assert sec_value(db, CIK, "eps_diluted", ACCN, FY_END, "10-K", sec_settings) == (
        6.08,
        "EarningsPerShareDiluted",
    )


def test_instant_field_needs_instant_fact(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Assets", 9.0, FY_END, ACCN, start=FY_START)  # a duration: not a balance

    assert sec_value(db, CIK, "total_assets", ACCN, FY_END, "10-K", sec_settings) is None

    add_fact(db, CIK, "Assets", 364_980e6, FY_END, ACCN)

    assert sec_value(db, CIK, "total_assets", ACCN, FY_END, "10-K", sec_settings) == (364_980e6, "Assets")


def test_end_within_tolerance_is_accepted(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Assets", 5.0, date(2024, 10, 1), ACCN)  # 3 days after

    assert sec_value(db, CIK, "total_assets", ACCN, FY_END, "10-K", sec_settings) == (5.0, "Assets")


def test_end_outside_tolerance_is_rejected(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Assets", 5.0, date(2024, 10, 2), ACCN)  # 4 days after

    assert sec_value(db, CIK, "total_assets", ACCN, FY_END, "10-K", sec_settings) is None


def test_exact_end_beats_near_end(db: Session, sec_settings: Settings) -> None:
    add_fact(db, CIK, "Assets", 7.0, date(2024, 9, 27), ACCN)
    add_fact(db, CIK, "Assets", 8.0, FY_END, ACCN)
    add_fact(db, CIK, "Assets", 9.0, date(2024, 9, 29), ACCN)

    assert sec_value(db, CIK, "total_assets", ACCN, FY_END, "10-K", sec_settings) == (8.0, "Assets")


def test_unknown_field_raises(db: Session, sec_settings: Settings) -> None:
    with pytest.raises(ValueError, match="gross_margin"):
        sec_value(db, CIK, "gross_margin", ACCN, FY_END, "10-K", sec_settings)


# --- compare --------------------------------------------------------------------------------------------


def test_not_in_sec_beats_not_extracted(sec_settings: Settings) -> None:
    assert compare("revenue", None, None, sec_settings) == (FieldCheckStatus.NOT_IN_SEC, None)
    assert compare("revenue", 5.0, None, sec_settings) == (FieldCheckStatus.NOT_IN_SEC, None)
    assert compare("revenue", None, 5.0, sec_settings) == (FieldCheckStatus.NOT_EXTRACTED, None)


@pytest.mark.parametrize(
    ("extracted", "sec", "status"),
    [
        (1_000_000.0, 1_000_000.0, FieldCheckStatus.MATCH),
        (1_005_000.0, 1_000_000.0, FieldCheckStatus.MATCH),  # exactly 0.5%
        (995_000.0, 1_000_000.0, FieldCheckStatus.MATCH),
        (1_005_100.0, 1_000_000.0, FieldCheckStatus.MISMATCH),  # 0.51%
        (994_900.0, 1_000_000.0, FieldCheckStatus.MISMATCH),
        (-100_400.0, -100_000.0, FieldCheckStatus.MATCH),  # a loss, 0.4%
        (100_000.0, -100_000.0, FieldCheckStatus.MISMATCH),  # sign flipped
    ],
)
def test_money_tolerance_edges(
    sec_settings: Settings, extracted: float, sec: float, status: FieldCheckStatus
) -> None:
    assert compare("net_income", extracted, sec, sec_settings)[0] == status


def test_rel_diff_is_signed(sec_settings: Settings) -> None:
    assert compare("revenue", 1_037.0, 1_000.0, sec_settings) == (FieldCheckStatus.MISMATCH, pytest.approx(0.037))
    assert compare("revenue", 963.0, -1_000.0, sec_settings)[1] == pytest.approx(1.963)


def test_money_sec_zero(sec_settings: Settings) -> None:
    assert compare("cash_and_equivalents", 0.0, 0.0, sec_settings) == (FieldCheckStatus.MATCH, None)
    assert compare("cash_and_equivalents", 1.0, 0.0, sec_settings) == (FieldCheckStatus.MISMATCH, None)


@pytest.mark.parametrize(
    ("extracted", "sec", "status"),
    [
        (6.08, 6.08, FieldCheckStatus.MATCH),
        (1.01, 1.00, FieldCheckStatus.MATCH),  # exactly $0.01 (float diff 0.010000000000000009)
        (0.99, 1.00, FieldCheckStatus.MATCH),
        (1.011, 1.00, FieldCheckStatus.MISMATCH),
        (0.989, 1.00, FieldCheckStatus.MISMATCH),
        (0.01, 0.0, FieldCheckStatus.MATCH),  # EPS uses absolute difference, so sec 0 is fine
        (-0.42, -0.41, FieldCheckStatus.MATCH),
    ],
)
def test_eps_tolerance_edges(sec_settings: Settings, extracted: float, sec: float, status: FieldCheckStatus) -> None:
    assert compare("eps_diluted", extracted, sec, sec_settings)[0] == status


def test_compare_unknown_field_raises(sec_settings: Settings) -> None:
    with pytest.raises(ValueError, match="company_name"):
        compare("company_name", 1.0, 1.0, sec_settings)
