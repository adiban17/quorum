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


def test_misaligned_find_tables_rows_fall_back_to_words() -> None:
    # On unruled text the table finder pairs the "Net sales:" label with the years line above it; such a table is
    # rejected and the page is read from its words.
    table = read_table(build_pdf([income_page()])[0])
    assert table.source == "words"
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


# --------------------------------------------------------------------------- real layouts (train-split tuning)


def test_years_on_the_units_line_with_a_day_number(words_only: None) -> None:  # PG
    page = [
        Row("38 The Procter & Gamble Company"),
        "Consolidated Statements of Earnings",
        Row("Amounts in millions except per share amounts; fiscal years ended June 30", ["2026", "2025", "2024"]),
        Row("NET SALES", ["87,032", "84,284", "84,039"]),
        Row("Cost of products sold", ["43,362", "41,164", "40,848"]),
        Row("NET EARNINGS", ["16,144", "16,065", "14,974"]),
    ]
    table = read_table(build_pdf([page])[0])
    assert table.column_years == {0: 2026, 1: 2025, 2: 2024}
    assert _cells(table, "NET SALES")[0] == "87,032"


def test_page_number_line_does_not_end_the_header(words_only: None) -> None:  # PG balance sheet
    page = [
        Row("The Procter & Gamble Company", ["", "39"]),
        "Consolidated Balance Sheets",
        Row("Amounts in millions except stated values; as of June 30", ["2026", "2025"]),
        Row("Cash and cash equivalents", ["9,942", "9,556"]),
        Row("Accounts receivable", ["6,056", "6,185"]),
        Row("TOTAL ASSETS", ["126,521", "125,231"]),
    ]
    assert read_table(build_pdf([page])[0]).column_years == {0: 2026, 1: 2025}


def test_stray_text_numbers_do_not_make_columns(words_only: None) -> None:
    rows = [Row(f"Line item {chr(64 + i)}", [f"{i},100", f"{i},200"]) for i in range(1, 12)]
    page = [Years(2024, 2023), *rows]
    pdf = build_pdf([page])
    doc = pymupdf.open()
    target = doc.new_page(width=612, height=792)
    target.show_pdf_page(target.rect, pdf, 0)
    for y in (500, 514):  # text lines whose numbers sit far left of the table's columns
        target.insert_text((72, y), "Treasury stock (shares held: 1,685.4", fontname=FONT, fontsize=SIZE)
    table = read_table(pymupdf.open("pdf", doc.tobytes())[0])
    assert len(table.column_centres) == 2 and table.column_years == {0: 2024, 1: 2023}


def test_value_cut_at_the_page_edge_stays_a_cell(words_only: None) -> None:  # CVX
    page = [Years(2025, 2024, 2023), Row("Other", ["(158)", "(1,784)", "1,0"]),
            Row("Net Cash Provided by Operating Activities", ["33,939", "31,492", "35,6"]),
            Row("Capital expenditures", ["(16,394)", "(16,448)", "(15,829)"])]
    table = read_table(build_pdf([page])[0])
    assert _cells(table, "Net Cash Provided by Operating Activities") == {0: "33,939", 1: "31,492", 2: "35,6"}


def _gilead_page() -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 100
    for label, values in [("", ["2025", "2024"]), ("Total revenues", ["29,443", "28,754"]),
                          ("Net income attributable to Gilead", ["8,510", "480"])]:
        page.draw_rect(pymupdf.Rect(60, y - 11, 540, y + 3), color=(0, 0, 0), width=0.5)
        page.draw_line((380, y - 11), (380, y + 3))
        page.draw_line((460, y - 11), (460, y + 3))
        page.insert_text((64, y), label, fontname=FONT, fontsize=SIZE)
        for value, right in zip(values, (450, 530), strict=True):
            page.insert_text((_right(value, right), y), value, fontname=FONT, fontsize=SIZE)
        y += 14
    y += 20
    for label, values in [("Basic earnings per share attributable to Gilead", ["6.84", "0.38"]),
                          ("Diluted earnings per share attributable to Gilead", ["6.78", "0.38"])]:
        page.insert_text((64, y), label, fontname=FONT, fontsize=SIZE)
        for value, right in zip(values, (450, 530), strict=True):
            page.insert_text((_right(value, right), y), value, fontname=FONT, fontsize=SIZE)
        y += 14
    return pymupdf.open("pdf", doc.tobytes())[0]


def test_lines_below_a_found_table_are_kept() -> None:  # GILD
    table = read_table(_gilead_page())
    assert table.source == "find_tables"
    assert _cells(table, "Diluted earnings per share attributable to Gilead") == {0: "6.78", 1: "0.38"}
