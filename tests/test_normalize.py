"""quorum.extract.normalize: numbers, dashes, footnotes, units, scaling, dates and row labels."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from quorum.extract.normalize import (
    find_multiplier,
    normalize_label,
    page_multiplier,
    parse_long_date,
    parse_number,
    printed_amount,
    scale,
)

# --------------------------------------------------------------------------- parse_number


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,234", Decimal(1234)),
        ("391,035", Decimal(391035)),
        ("1,234,567", Decimal(1234567)),
        ("42", Decimal(42)),
        ("0", Decimal(0)),
        ("(1,234)", Decimal(-1234)),
        ("( 1,234 )", Decimal(-1234)),
        ("$(1,234)", Decimal(-1234)),
        ("$ (1,234)", Decimal(-1234)),
        ("($1,234)", Decimal(-1234)),
        ("(1,234", Decimal(-1234)),
        ("-1,234", Decimal(-1234)),
        ("−1,234", Decimal(-1234)),  # unicode minus
        ("$1,234", Decimal(1234)),
        ("$ 1,234", Decimal(1234)),
        ("  1,234  ", Decimal(1234)),
        ("6.08", Decimal("6.08")),
        ("$ 6.08", Decimal("6.08")),
        ("(0.52)", Decimal("-0.52")),
        ("1,234.5", Decimal("1234.5")),
        (".75", Decimal("0.75")),
        ("1,234(a)", Decimal(1234)),
        ("1,234 (b)", Decimal(1234)),
        ("(a) 1,234", Decimal(1234)),
        ("1,234*", Decimal(1234)),
        ("1,234†", Decimal(1234)),  # dagger
        ("(1,234)(c)", Decimal(-1234)),
        ("(1,234)*", Decimal(-1234)),
    ],
)
def test_parse_number_values(raw: str, expected: Decimal) -> None:
    assert parse_number(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "-",
        "–",  # en dash
        "—",  # em dash
        "$ —",
        "$–",
        "(—)",
        "",
        "   ",
        None,
        "n/a",
        "NM",
        "Total assets",
        "12%",
        "1,2345",  # bad grouping
        "1.2.3",
        "$",
        "()",
    ],
)
def test_parse_number_none(raw: str | None) -> None:
    assert parse_number(raw) is None


def test_parse_number_digit_in_parentheses_is_negative_not_footnote() -> None:
    assert parse_number("(1)") == Decimal(-1)


# --------------------------------------------------------------------------- units


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(In millions, except per share amounts)", Decimal(10**6)),
        ("($ in millions)", Decimal(10**6)),
        ("(Dollars in thousands)", Decimal(1000)),
        ("(in thousands, except share data)", Decimal(1000)),
        ("(In billions)", Decimal(10**9)),
        ("(Millions of dollars)", Decimal(10**6)),
        ("(Thousands of U.S. dollars)", Decimal(1000)),
        ("IN MILLIONS", Decimal(10**6)),
    ],
)
def test_find_multiplier(text: str, expected: Decimal) -> None:
    assert find_multiplier(text) == expected


@pytest.mark.parametrize("text", ["Total assets 1,234", "", "millions of customers", "we invested in growth"])
def test_find_multiplier_none(text: str) -> None:
    assert find_multiplier(text) is None


def test_page_multiplier_prefers_page() -> None:
    assert page_multiplier("(in thousands)", "(in millions)") == (Decimal(1000), True)


def test_page_multiplier_falls_back_to_previous_page() -> None:
    assert page_multiplier("Total assets 1,234", "(In millions)") == (Decimal(10**6), True)


def test_page_multiplier_none_found_is_one() -> None:
    assert page_multiplier("Total assets 1,234", None) == (Decimal(1), False)
    assert page_multiplier("Total assets 1,234", "nothing here") == (Decimal(1), False)


# --------------------------------------------------------------------------- scale


def test_scale_money() -> None:
    assert scale(Decimal(391035), Decimal(10**6), per_share=False) == Decimal(391035000000)


def test_scale_negative_thousands() -> None:
    assert scale(Decimal(-1234), Decimal(1000), per_share=False) == Decimal(-1234000)


def test_scale_per_share_never_multiplied() -> None:
    assert scale(Decimal("6.08"), Decimal(10**6), per_share=True) == Decimal("6.08")


def test_scale_none() -> None:
    assert scale(None, Decimal(10**6), per_share=False) is None


@pytest.mark.parametrize(
    ("value", "multiplier", "per_share", "expected"),
    [
        (391035000000.0, Decimal(10**6), False, "391,035"),
        (-1234000.0, Decimal(1000), False, "1,234"),
        (6.08, Decimal(10**6), True, "6.08"),
        (-0.5, Decimal(1), True, "0.50"),
    ],
)
def test_printed_amount(value: float, multiplier: Decimal, per_share: bool, expected: str) -> None:
    assert printed_amount(value, multiplier, per_share) == expected


# --------------------------------------------------------------------------- dates


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("December 28, 2024", date(2024, 12, 28)),
        ("September 28,2024", date(2024, 9, 28)),
        ("Sept. 28, 2024", date(2024, 9, 28)),
        ("Sep 28, 2024", date(2024, 9, 28)),
        ("JUNE 30, 2023", date(2023, 6, 30)),
        ("Jan. 31, 2025", date(2025, 1, 31)),
        ("for the year ended May 31, 2024 and more", date(2024, 5, 31)),
    ],
)
def test_parse_long_date(text: str, expected: date) -> None:
    assert parse_long_date(text) == expected


@pytest.mark.parametrize("text", ["February 30, 2024", "2024-09-28", "Month 1, 2024", "", "December 2024"])
def test_parse_long_date_none(text: str) -> None:
    assert parse_long_date(text) is None


# --------------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Total assets", "total assets"),
        ("  Total   Assets  ", "total assets"),
        ("Net sales:", "net sales"),
        ("Total assets ..........", "total assets"),
        ("Net income (a)", "net income"),
        ("Net income*", "net income"),
        ("Total revenues $", "total revenues"),
        ("Shareholders’ equity", "shareholders' equity"),
    ],
)
def test_normalize_label(label: str, expected: str) -> None:
    assert normalize_label(label) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Year Ended December 31 (Millions, except per share amounts)",  # AXP
        "December 31 (Millions, except share data)",
        "(millions, except per share amounts)",  # NEE
        "(millions)",
        "millions except per-share amounts",  # OXY
        "Header\nmillions\nmore",
        "(MILLIONS, EXCEPT PER SHARE DATA)",  # PFE
        "Amounts in millions except per share amounts; fiscal years ended June 30",  # PG
    ],
)
def test_find_multiplier_real_unit_lines(text: str) -> None:
    assert find_multiplier(text) == Decimal(10**6)


@pytest.mark.parametrize(
    "text",
    [
        "Millions of customers rely on our products and services around the world every single day.",
        "issued and outstanding 702 million shares as of December 31",
        "we have (millions of) users",
    ],
)
def test_find_multiplier_prose_is_not_units(text: str) -> None:
    assert find_multiplier(text) is None
