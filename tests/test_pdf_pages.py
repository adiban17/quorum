"""Tests for quorum.pdfutils.pages: page features from generated PDFs."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from quorum.pdfutils.pages import (
    Footer,
    PageFeatures,
    extract_page_features,
    footer_step,
    parse_footer,
    parse_footer_number,
)
from split_support import blank, body, cover, write_pdf


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("50 MASTERCARD 2024 FORM 10-K", (None, 50)),  # MA left pages
        ("MASTERCARD 2024 FORM 10-K 51", (None, 51)),  # MA right pages
        ("2025 FORM 10-K 28", (None, 28)),  # Nike
        ("Page 3 of 10", (None, 3)),
        ("page 1200", (None, 1200)),  # "Page N" allows up to 9999
        ("- 7 -", (None, 7)),
        ("-3-", (None, 3)),
        ("12", (None, 12)),
        ("F-12", ("F", 12)),
        ("A-3", ("A", 3)),
        ("S-1", ("S", 1)),
        ("F - 12", ("F", 12)),
        ("f-2", ("F", 2)),
        ("Page F-12", ("F", 12)),
        ("Apple Inc. | 2024 Form 10-K | 28", (None, 28)),
    ],
)
def test_parse_footer_accepts(line: str, expected: tuple[str | None, int]) -> None:
    assert parse_footer(line) == Footer(*expected)


@pytest.mark.parametrize(
    "line",
    [
        "2024 Annual Report",  # no page number
        "2024",  # a bare year
        "1000",  # bare numbers stop at 999
        "0",
        "Revenue 1,234 5,678",  # a table row: two non-year numbers
        "Total 12 45",
        "Consolidated statements of operations for 2024 and 2023 7",  # over 40 characters
        "10-K",
        "",
    ],
)
def test_parse_footer_rejects(line: str) -> None:
    assert parse_footer(line) is None


def test_parse_footer_number_checks_the_last_line_first() -> None:
    assert parse_footer_number(["12", "Table of contents"]) == Footer(None, 12)
    assert parse_footer_number(["Page 3", "F-4"]) == Footer("F", 4)
    assert parse_footer_number([]) is None


def test_extract_page_features(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "p.pdf", [cover("ACME"), body("ACME", 2), blank()])

    pages = extract_page_features(pdf)

    assert [p.index for p in pages] == [0, 1, 2]
    first, second, third = pages
    assert first.top_lines[:2] == ["UNITED STATES", "SECURITIES AND EXCHANGE COMMISSION"]
    assert first.largest_font_size == pytest.approx(20, abs=0.5)
    assert first.largest_font_text == "FORM 10-K"
    assert first.footer_page_number is None
    assert second.footer_page_number == 2
    assert second.bottom_lines[-1] == "2"
    assert len(second.bottom_lines) == 3
    assert 0 < second.digit_ratio < 0.2
    assert second.char_count > 100
    assert third == PageFeatures(index=2)


def test_top_lines_cap_at_twelve(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "p.pdf", [[(f"line {i}", 9) for i in range(20)]])
    (page,) = extract_page_features(pdf)
    assert page.top_lines == [f"line {i}" for i in range(12)]
    assert page.bottom_lines == ["line 17", "line 18", "line 19"]
    assert page.footer_page_number == 19  # the lowest row is short text ending in a number


def test_footer_is_the_lowest_row_wherever_it_sits(tmp_path: Path) -> None:
    short_page = [("Body text of a short page.", 9.0), ("2025 FORM 10-K 28", 9.0)]  # ends near y = 80
    section = [("Notes to the financial statements.", 9.0), ("F-12", 9.0, 775.0)]
    year_only = [("Body text above a year.", 9.0), ("2024", 9.0, 775.0)]
    table_row = [("Body text above a table.", 9.0), ("Revenue 1,234 5,678", 9.0, 775.0)]
    pdf = write_pdf(tmp_path / "f.pdf", [short_page, section, year_only, table_row])

    pages = extract_page_features(pdf)

    assert (pages[0].footer_prefix, pages[0].footer_page_number) == (None, 28)
    assert (pages[1].footer_prefix, pages[1].footer_page_number) == ("F", 12)
    assert pages[2].footer_page_number is None  # a lowest row of just "2024" is not a footer
    assert pages[3].footer_page_number is None


def test_footer_row_is_read_right_to_left(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 100), "Body text of the page with enough words.", fontsize=9)
    page.insert_text((50, 775), "Acme Corp 2025 Annual Report", fontsize=9)
    page.insert_text((540, 775), "12", fontsize=9)
    doc.save(tmp_path / "row.pdf")
    doc.close()

    (features,) = extract_page_features(tmp_path / "row.pdf")
    assert (features.footer_prefix, features.footer_page_number) == (None, 12)


@pytest.mark.parametrize(
    ("prev", "cur", "expected"),
    [
        ((None, 4), (None, 5), "continues"),
        ((None, 4), (None, 9), "breaks"),
        ((None, 14), (None, 1), "breaks"),
        ((None, 98), ("F", 1), None),  # a new section: neither a break nor a continuation
        (("F", 1), ("F", 2), "continues"),
        (("F", 2), ("F", 5), "breaks"),
        (("F", 9), ("S", 10), None),
        ((None, None), (None, 5), None),  # unknown is never a break
        ((None, 4), (None, None), None),
        ((None, None), (None, None), None),
    ],
)
def test_footer_step(prev: tuple, cur: tuple, expected: str | None) -> None:
    def page(footer: tuple) -> PageFeatures:
        return PageFeatures(index=0, footer_prefix=footer[0], footer_page_number=footer[1])

    assert footer_step(page(prev), page(cur)) == expected
