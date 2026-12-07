"""quorum.extract.tables: find_tables() and the word-grouping fallback, columns, header years, merged tokens."""

from __future__ import annotations

import pymupdf
import pytest

from extract_support import FONT, SIZE, Row, Years, balance_page, build_pdf, income_page
from quorum.extract import tables
from quorum.extract.tables import is_numeric_text, read_table


@pytest.fixture
def words_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "_table_lines", lambda page: None)


def _cells(table: tables.ParsedTable, label: str) -> dict[int, str]:
    row = next(r for r in table.rows if r.label == label)
    return {column: cell.text for column, cell in row.cells.items()}


def test_find_tables_path() -> None:
    table = read_table(build_pdf([income_page()])[0])
    assert table.source == "find_tables"
    assert table.column_years == {0: 2024, 1: 2023, 2: 2022}
    assert _cells(table, "Total net sales") == {0: "391,035", 1: "383,285", 2: "394,328"}
    assert _cells(table, "Net sales:") == {}  # the header years are not cells


def test_word_fallback(words_only: None) -> None:
    table = read_table(build_pdf([income_page()])[0])
    assert table.source == "words"
    assert len(table.column_centres) == 3
    assert table.column_years == {0: 2024, 1: 2023, 2: 2022}
    assert _cells(table, "Total net sales") == {0: "391,035", 1: "383,285", 2: "394,328"}
    assert _cells(table, "Diluted")[0] == "6.08"
    assert _cells(table, "Earnings per share:") == {}


def test_both_paths_agree_on_balance_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    page = build_pdf([balance_page()])[0]
    found = read_table(page)
    monkeypatch.setattr(tables, "_table_lines", lambda page: None)
    words = read_table(page)
    assert found.column_years == words.column_years == {0: 2024, 1: 2023}
    assert _cells(found, "Total assets") == _cells(words, "Total assets") == {0: "364,980", 1: "352,583"}


def _page_with(placements: list[tuple[float, float, str]]) -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for x, y, text in placements:
        page.insert_text((x, y), text, fontname=FONT, fontsize=SIZE)
    return pymupdf.open("pdf", doc.tobytes())[0]


def _right(text: str, right: float) -> float:
    return right - pymupdf.get_text_length(text, fontname=FONT, fontsize=SIZE)


def test_dollar_signs_and_split_parentheses_merge(words_only: None) -> None:
    rows = []
    y = 100
    for label, value in [("Revenue", "1,234"), ("Other expense", "(5,000"), ("Net income", "7,890"), ("Tax", "12")]:
        rows += [(72, y, label), (350, y, "$"), (_right(value, 420), y, value)]
        if value.startswith("("):
            rows.append((421, y, ")"))
        y += 14
    table = read_table(_page_with(rows))
    assert _cells(table, "Revenue") == {0: "1,234"}
    assert _cells(table, "Other expense") == {0: "(5,000)"}


def test_two_line_date_header(words_only: None) -> None:
    placements = [
        (_right("December 31,", 420), 80, "December 31,"),
        (_right("December 31,", 500), 80, "December 31,"),
        (_right("2024", 420), 94, "2024"),
        (_right("2023", 500), 94, "2023"),
    ]
    y = 110
    for label, values in [("Cash", ("100", "90")), ("Total assets", ("1,000", "900")), ("Debt", ("50", "40"))]:
        placements += [(72, y, label), (_right(values[0], 420), y, values[0]), (_right(values[1], 500), y, values[1])]
        y += 14
    table = read_table(_page_with(placements))
    assert table.column_years == {0: 2024, 1: 2023}
    assert _cells(table, "Total assets") == {0: "1,000", 1: "900"}


def test_years_in_a_sentence_above_the_header_lose_to_the_header_row(words_only: None) -> None:
    pdf = build_pdf([["For the years ended 2021 and 2020", Years(2024, 2023), Row("Revenue", ["10", "9"]),
                      Row("Total revenue", ["10", "9"]), Row("Net income", ["1", "2"])]])
    assert read_table(pdf[0]).column_years == {0: 2024, 1: 2023}


def test_leading_stray_number_stays_in_label(words_only: None) -> None:
    pdf = build_pdf([[Years(2024, 2023), Row("Senior notes due 2030", ["1,234", "1,000"]),
                      Row("Term loan", ["500", "400"]), Row("Total debt", ["1,734", "1,400"])]])
    table = read_table(pdf[0])
    assert _cells(table, "Senior notes due 2030") == {0: "1,234", 1: "1,000"}


def test_dash_cells(words_only: None) -> None:
    pdf = build_pdf([[Years(2024, 2023), Row("Revenue", ["10", "9"]), Row("Goodwill impairment", ["-", "45"]),
                      Row("Net income", ["1", "2"])]])
    assert _cells(read_table(pdf[0]), "Goodwill impairment") == {0: "-", 1: "45"}  # base-14 fonts lack em dash


def test_page_without_numbers_has_no_columns() -> None:
    table = read_table(build_pdf([["Item 7. Management's Discussion", "Some text."]])[0])
    assert table.column_centres == [] and table.column_years == {}


def test_row_at() -> None:
    table = read_table(build_pdf([income_page()])[0])
    row = next(r for r in table.rows if r.label == "Net income")
    assert table.row_at((row.y0 + row.y1) / 2) is row
    assert table.row_at(5000) is None


@pytest.mark.parametrize(("text", "expected"), [("1,234", True), ("(5)", True), ("—", True), ("$", False),
                                                ("Revenue", False), ("2024", True)])
def test_is_numeric_text(text: str, expected: bool) -> None:
    assert is_numeric_text(text) is expected
