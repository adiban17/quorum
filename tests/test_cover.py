"""quorum.extract.cover: FORM 10-K, fiscal year end and the registrant name above "Exact name of registrant"."""

from __future__ import annotations

import pytest

from extract_support import build_pdf, cover_page, text_page
from quorum.extract.cover import (
    company_name,
    company_name_fallback,
    extract_cover,
    form_type,
    period_end_text,
)


@pytest.mark.parametrize("text", ["FORM 10-K", "Form 10-K", "FORM  10-K\n", "FORM\n10-K", "FORM 10-K/A"])
def test_form_type_found(text: str) -> None:
    assert form_type(text) == "10-K"


@pytest.mark.parametrize("text", ["FORM 10-KT", "FORM 10-Q", "10-K", "FORM 8-K", ""])
def test_form_type_not_found(text: str) -> None:
    assert form_type(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("For the fiscal year ended September 28, 2024", "September 28, 2024"),
        ("FOR THE YEAR ENDED DECEMBER 31, 2023", "DECEMBER 31, 2023"),
        ("for the fiscal\nyear ended\nJune 30, 2024", "June 30, 2024"),
        ("For the fiscal year ended Sept. 28, 2024", "Sept. 28, 2024"),
    ],
)
def test_period_end_text(text: str, expected: str) -> None:
    assert period_end_text(text) == expected


@pytest.mark.parametrize("text", ["For the quarterly period ended June 30, 2024", "year ended 2024", ""])
def test_period_end_text_none(text: str) -> None:
    assert period_end_text(text) is None


def test_company_name_is_line_above_exact_name() -> None:
    text = "Commission File Number: 001-36743\n\n  Apple   Inc.  \n(Exact name of registrant as specified in its charter)\n"
    assert company_name(text) == "Apple Inc."


def test_company_name_none_without_marker() -> None:
    assert company_name("Apple Inc.\nCalifornia") is None
    assert company_name("(Exact name of registrant as specified in its charter)") is None


def test_extract_cover_from_pdf() -> None:
    pdf = build_pdf([text_page("Some packet cover note"), cover_page("ACME CORPORATION", "December 31, 2024")])
    found = extract_cover(pdf, 1, 2)
    assert found["form_type"] is not None and found["form_type"].raw_text == "10-K"
    assert found["form_type"].page_no == 2
    assert found["period_end"] is not None and found["period_end"].raw_text == "2024-12-31"
    assert found["company_name"] is not None and found["company_name"].raw_text == "ACME CORPORATION"
    assert found["company_name"].bbox is not None and found["company_name"].confidence == 0.95


def test_extract_cover_only_reads_first_two_pages() -> None:
    pdf = build_pdf([text_page("a"), text_page("b"), cover_page()])
    assert extract_cover(pdf, 1, 3) == {"company_name": None, "form_type": None, "period_end": None}


# --------------------------------------------------------------------------- real layouts (train-split tuning)


def test_period_end_on_a_two_column_cover() -> None:  # JPM
    text = "FORM 10-K\nFor the fiscal year ended\nCommission file\nDecember 31, 2025\nnumber 1-5805"
    assert period_end_text(text) == "December 31, 2025"


def test_period_end_with_non_breaking_spaces() -> None:  # PG
    assert period_end_text("For the Fiscal Year Ended June\xa030, 2026") == "June 30, 2026"


def test_period_end_too_far_away_is_not_taken() -> None:
    text = "For the fiscal year ended " + "x " * 40 + "December 31, 2025"
    assert period_end_text(text) is None


def test_name_after_commission_file_without_registrant_line() -> None:  # PG, ABT
    pg = "Commission File No. 1-434\nTHE PROCTER & GAMBLE COMPANY\nOne Procter & Gamble Plaza, Cincinnati, Ohio 45202"
    assert company_name(pg) is None
    assert company_name_fallback(pg) == "THE PROCTER & GAMBLE COMPANY"
    abt = "Commission file number 1-2189\nAbbott Laboratories\nAn Illinois Corporation\n36-0698440"
    assert company_name_fallback(abt) == "Abbott Laboratories"


def test_state_of_incorporation_is_not_a_name() -> None:  # ABT
    assert company_name_fallback("An Illinois Corporation\nAbbott Laboratories Inc.") == "Abbott Laboratories Inc."


def test_registrant_label_then_value() -> None:  # BAC
    text = (
        "Commission file number:\n1-6523\nExact name of registrant as specified in its charter:\n"
        "Bank of America Corporation\nState or other jurisdiction of incorporation or organization:\nDelaware"
    )
    assert company_name(text) == "Bank of America Corporation"


def test_registrant_table_cover() -> None:  # NEE
    text = (
        "Commission\nFile\nNumber\nExact name of registrants as specified in their\n"
        "charters, address of principal executive offices and\nregistrants' telephone number\nIRS Employer\n"
        "Identification\nNumber\n1-8841\nNEXTERA ENERGY, INC.\n59-2449419"
    )
    assert company_name(text) == "NEXTERA ENERGY, INC."


def test_name_with_cover_vocabulary_kept_when_it_has_a_suffix() -> None:
    text = "Intercontinental Exchange, Inc.\n(Exact name of registrant as specified in its charter)"
    assert company_name(text) == "Intercontinental Exchange, Inc."


def test_fallback_name_has_weak_confidence() -> None:
    page = [
        "UNITED STATES SECURITIES AND EXCHANGE COMMISSION",
        "Form 10-K",
        "For the Fiscal Year Ended June 30, 2026",
        "Commission File No. 1-434",
        "THE PROCTER & GAMBLE COMPANY",
    ]
    found = extract_cover(build_pdf([page]), 1, 1)
    assert found["company_name"] is not None
    assert found["company_name"].raw_text == "THE PROCTER & GAMBLE COMPANY"
    assert found["company_name"].confidence == 0.75
    assert found["period_end"] is not None and found["period_end"].raw_text == "2026-06-30"
