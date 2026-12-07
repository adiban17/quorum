"""Tests for quorum.pdfutils.pages: page features from generated PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest

from quorum.pdfutils.pages import PageFeatures, extract_page_features, parse_footer_number
from split_support import blank, body, cover, write_pdf


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["text", "12"], 12),
        (["Page 12"], 12),
        (["page 7 of 40"], 7),
        (["- 12 -"], 12),
        (["-3-"], 3),
        (["12", "Table of contents"], 12),  # last line first, then upwards
        (["Total revenue 12"], None),
        (["0"], None),
        ([], None),
    ],
)
def test_parse_footer_number(lines: list[str], expected: int | None) -> None:
    assert parse_footer_number(lines) == expected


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
    assert page.footer_page_number is None
