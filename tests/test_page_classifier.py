"""quorum.classify.page_classifier: statement titles, page signals, continuation pages and EX-13 10-Ks."""

from __future__ import annotations

import logging

import pytest

from extract_support import (
    Row,
    Years,
    balance_continuation_page,
    balance_page,
    build_pdf,
    cash_flow_page,
    cover_page,
    income_page,
    index_page,
    notes_page,
    tenk_pages,
    text_page,
    toc_page,
)
from quorum.classify.page_classifier import (
    classify_texts,
    find_statement_pages,
    is_toc_page,
    matched_titles,
    page_signals,
)
from quorum.db.status import Statement

INCOME, BALANCE, CASH_FLOW = Statement.INCOME, Statement.BALANCE, Statement.CASH_FLOW


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("CONSOLIDATED STATEMENTS OF OPERATIONS", {INCOME}),
        ("Consolidated Statement of Income", {INCOME}),
        ("CONSOLIDATED STATEMENTS OF EARNINGS", {INCOME}),
        ("CONSOLIDATED STATEMENTS OF COMPREHENSIVE INCOME", set()),
        ("CONSOLIDATED STATEMENTS OF OPERATIONS AND COMPREHENSIVE INCOME", set()),
        ("CONSOLIDATED BALANCE SHEETS", {BALANCE}),
        ("Consolidated Balance Sheet", {BALANCE}),
        ("CONSOLIDATED STATEMENTS OF FINANCIAL CONDITION", {BALANCE}),
        ("Statement of Financial Position", {BALANCE}),
        ("CONSOLIDATED STATEMENTS OF CASH FLOWS", {CASH_FLOW}),
        ("Consolidated Statement of Cash Flow", {CASH_FLOW}),
        ("STATEMENTS OF OPERATIONS", set()),  # not consolidated
        ("CONSOLIDATED STATEMENTS OF SHAREHOLDERS' EQUITY", set()),
    ],
)
def test_title_regexes(line: str, expected: set[Statement]) -> None:
    assert matched_titles([line]) == expected


def test_title_line_ending_with_period_is_a_sentence() -> None:
    assert matched_titles(["Cash flows are shown in our Consolidated Statements of Cash Flows."]) == set()


def test_title_line_over_80_characters_is_a_sentence() -> None:
    line = "The following table summarizes the Consolidated Statements of Cash Flows for the years shown"
    assert len(line) > 80
    assert matched_titles([line]) == set()


def test_title_only_in_top_ten_lines() -> None:
    lines = [f"line {i}" for i in range(10)] + ["CONSOLIDATED BALANCE SHEETS"]
    assert matched_titles(lines) == set()


def test_statement_link_at_top_is_not_a_toc() -> None:
    assert not is_toc_page(["Table of Contents", "CONSOLIDATED BALANCE SHEETS", "Total assets 364,980"])


def test_toc_page_detected() -> None:
    assert is_toc_page(toc_page())


def test_tenk_pages_found_with_continuation() -> None:
    pdf = build_pdf(tenk_pages())
    hits = find_statement_pages(pdf, 1, pdf.page_count)
    assert hits[INCOME].pages == [5]
    assert hits[BALANCE].pages == [6, 7]  # the liabilities page carries on
    assert hits[CASH_FLOW].pages == [8]
    assert all(hit.score == 1.0 for hit in hits.values())


def test_page_range_is_respected_and_absolute() -> None:
    pdf = build_pdf([text_page("8-K"), *tenk_pages()])
    hits = find_statement_pages(pdf, 2, pdf.page_count)
    assert hits[INCOME].pages == [6]
    assert find_statement_pages(pdf, 1, 4) == {}


def test_page_range_outside_pdf_raises() -> None:
    pdf = build_pdf([text_page("x")])
    with pytest.raises(ValueError, match="outside"):
        find_statement_pages(pdf, 1, 2)


def _numeric_rows() -> list:
    return [Years(2024, 2023, 2022)] + [
        Row(f"Line item {i}", [f"{i},123", f"{i},456", f"{i},789"]) for i in range(1, 12)
    ] + [Row("Net income", ["93,736", "96,995", "99,803"]), Row("Total assets", ["1,000", "900", "800"])]


def test_toc_page_with_titles_and_numbers_rejected() -> None:
    toc = [*toc_page()[:2], "CONSOLIDATED STATEMENTS OF OPERATIONS", *toc_page()[2:], *_numeric_rows()]
    signals = page_signals(build_pdf([toc])[0].get_text())
    assert INCOME in signals.titles and signals.penalty
    assert find_statement_pages(build_pdf([toc]), 1, 1) == {}


def test_index_to_financial_statements_page_rejected() -> None:
    index = ["INDEX TO CONSOLIDATED FINANCIAL STATEMENTS", "Consolidated Balance Sheets 30", *_numeric_rows()]
    pdf = build_pdf([index])
    assert page_signals(pdf[0].get_text()).penalty
    assert find_statement_pages(pdf, 1, 1) == {}


def test_plain_index_page_rejected() -> None:
    pdf = build_pdf([index_page()])
    assert find_statement_pages(pdf, 1, 1) == {}


def test_notes_page_is_not_a_continuation() -> None:
    pdf = build_pdf([cash_flow_page(), notes_page()])
    assert find_statement_pages(pdf, 1, 2)[CASH_FLOW].pages == [1]


def test_page_with_a_new_title_is_not_a_continuation() -> None:
    comprehensive = income_page(title="CONSOLIDATED STATEMENTS OF COMPREHENSIVE INCOME")
    pdf = build_pdf([income_page(), comprehensive])
    hits = find_statement_pages(pdf, 1, 2)
    assert hits[INCOME].pages == [1]


def test_continuation_stops_at_another_statement() -> None:
    pdf = build_pdf([balance_page(), balance_continuation_page(), cash_flow_page()])
    hits = find_statement_pages(pdf, 1, 3)
    assert hits[BALANCE].pages == [1, 2]
    assert hits[CASH_FLOW].pages == [3]


def test_continued_title_of_same_statement_is_kept() -> None:
    continued = ["Table of Contents", "CONSOLIDATED BALANCE SHEETS (continued)", *balance_continuation_page()[1:]]
    pdf = build_pdf([balance_page(), continued])
    assert find_statement_pages(pdf, 1, 2)[BALANCE].pages == [1, 2]


def test_mdna_sentence_above_cash_flow_summary_not_picked() -> None:
    mdna = [
        "Liquidity and Capital Resources",
        "Cash flows are shown in our Consolidated Statements of Cash Flows.",
        Years(2024, 2023, 2022),
        Row("Cash generated by operating activities", ["118,254", "110,543", "122,151"]),
        Row("Cash used in investing activities", ["2,935", "3,705", "(22,354)"]),
        Row("Cash used in financing activities", ["(121,983)", "(108,488)", "(110,749)"]),
        Row("Increase in cash", ["(794)", "5,760", "(10,952)"]),
        Row("Capital expenditures", ["(9,447)", "(10,959)", "(10,708)"]),
        Row("Dividends paid", ["(15,234)", "(15,025)", "(14,841)"]),
        Row("Share repurchases", ["(94,949)", "(77,550)", "(89,402)"]),
    ]
    pdf = build_pdf([mdna])
    assert page_signals(pdf[0].get_text()).digit_share > 0.25
    assert find_statement_pages(pdf, 1, 1) == {}
    pdf = build_pdf([mdna, cash_flow_page()])
    assert find_statement_pages(pdf, 1, 2)[CASH_FLOW].pages == [2]


def test_long_title_line_page_not_picked() -> None:
    long_title = "The following table summarizes the Consolidated Statements of Cash Flows for the years shown"
    pdf = build_pdf([["Table of Contents", long_title, *cash_flow_page()[3:]]])
    assert find_statement_pages(pdf, 1, 1) == {}


def test_combined_filing_parent_wins_tie() -> None:
    parent = [income_page(), balance_page(), cash_flow_page()]
    subsidiary = [
        income_page(),
        balance_page(),
        cash_flow_page(),
    ]
    pdf = build_pdf([cover_page(), *parent, notes_page(), *subsidiary])
    hits = find_statement_pages(pdf, 1, pdf.page_count)
    assert hits[INCOME].pages[0] == 2
    assert hits[BALANCE].pages[0] == 3
    assert hits[CASH_FLOW].pages[0] == 4
    assert hits[INCOME].score == hits[BALANCE].score == 1.0


def test_ex13_10k_returns_empty_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    item8 = text_page(
        "Item 8. Financial Statements and Supplementary Data",
        "The information required by this Item is incorporated herein by reference",
        "to the 2024 Annual Report to Shareholders, filed as Exhibit 13 to this Form 10-K.",
    )
    pdf = build_pdf([cover_page(), item8])
    texts = [page.get_text() for page in pdf]
    with caplog.at_level(logging.WARNING, logger="quorum.classify.page_classifier"):
        result = classify_texts(texts, 1, "packet_id=7 document=3")
    assert result.hits == {} and result.ex13
    assert "packet_id=7 document=3" in caplog.text and "Exhibit 13" in caplog.text
    assert find_statement_pages(pdf, 1, 2) == {}


def test_no_statements_without_ex13_is_not_flagged() -> None:
    texts = [page.get_text() for page in build_pdf([cover_page(), text_page("Item 8. See below.")])]
    assert classify_texts(texts, 1) .ex13 is False
