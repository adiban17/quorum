"""quorum.extract.rules (through extract_pages): labels, column choice, units, EPS, noncontrolling rows, boxes."""

from __future__ import annotations

import logging
from decimal import Decimal
from pathlib import Path

import pytest

from extract_support import (
    TOTAL_ASSETS,
    Row,
    Years,
    balance_continuation_page,
    balance_page,
    build_pdf,
    cover_page,
    income_page,
    pick,
    tenk_pages,
)
from quorum.config import ConfigError, Settings
from quorum.extract.rules import EXACT, FUZZY, LabelEntry, choose_column, load_row_labels, match_label
from quorum.extract.schema import DocumentExtraction
from quorum.extract.stage import extract_pages
from quorum.extract.tables import ParsedTable

M = Decimal(10**6)


def run(pages: list, settings: Settings, period: str = "September 28, 2024", **kwargs: object) -> DocumentExtraction:
    pdf = build_pdf([cover_page(period=period), *pages])
    return extract_pages(pdf, 1, pdf.page_count, settings=settings, **kwargs)  # type: ignore[arg-type]


def value(result: DocumentExtraction, name: str) -> Decimal | None:
    found = result.fields[name]
    return found.value if found is not None else None


def test_full_10k(sec_settings: Settings) -> None:
    pdf = build_pdf(tenk_pages())
    result = extract_pages(pdf, 1, pdf.page_count, settings=sec_settings)
    assert value(result, "revenue") == 391_035 * M
    assert value(result, "net_income") == 93_736 * M
    assert value(result, "eps_diluted") == Decimal("6.08")
    assert value(result, "total_assets") == 364_980 * M
    assert value(result, "cash_and_equivalents") == 29_943 * M
    assert value(result, "operating_cash_flow") == 118_254 * M
    for name in ("revenue", "net_income", "eps_diluted", "total_assets", "operating_cash_flow"):
        found = result.fields[name]
        assert found is not None and found.confidence == 0.95 and found.method.value == "rules"
    eps = result.fields["eps_diluted"]
    assert eps is not None and eps.multiplier == 1 and eps.raw_text == "6.08"


def test_prior_year_first_column_choice(sec_settings: Settings) -> None:
    result = run([income_page(years=(2022, 2023, 2024))], sec_settings)
    assert value(result, "revenue") == 391_035 * M
    assert result.fields["revenue"].confidence == 0.95  # type: ignore[union-attr]
    assert value(result, "eps_diluted") == Decimal("6.08")


def test_first_column_fallback_without_header_years(sec_settings: Settings) -> None:
    result = run([income_page(years=())], sec_settings)
    assert value(result, "revenue") == 391_035 * M
    assert result.fields["revenue"].confidence == 0.75  # type: ignore[union-attr]


def test_newest_year_when_period_year_not_printed(sec_settings: Settings) -> None:
    result = run([income_page(years=(2022, 2023, 2024))], sec_settings, period="June 30, 2025")
    assert value(result, "revenue") == 391_035 * M
    assert result.fields["revenue"].confidence == 0.75  # type: ignore[union-attr]


def test_noncontrolling_row_skipped(sec_settings: Settings) -> None:
    extra = [
        Row("Net income attributable to noncontrolling interests", ["1,111", "1,000", "900"]),
        Row("Net income attributable to Acme Corporation", ["92,625", "95,995", "98,903"]),
    ]
    result = run([income_page(extra_rows=extra)], sec_settings)
    assert value(result, "net_income") == 92_625 * M
    assert result.fields["net_income"].row_label == "Net income attributable to Acme Corporation"  # type: ignore[union-attr]


def test_eps_diluted_after_per_share_line(sec_settings: Settings) -> None:
    page = [
        "CONSOLIDATED STATEMENTS OF OPERATIONS",
        "(In millions, except per-share amounts)",
        Years(2024, 2023, 2022),
        Row("Total net sales", ["391,035", "383,285", "394,328"]),
        Row("Diluted", ["7.77", "7.70", "7.60"]),  # before any "per share" line: not EPS
        Row("Net income", ["93,736", "96,995", "99,803"]),
        "Shares used in computing earnings per share:",
        Row("Basic", ["15,343,783", "15,744,231", "16,215,963"]),
        Row("Diluted", ["15,408,095", "15,812,547", "16,325,819"]),  # shares, not two decimals
        "Earnings per share:",
        Row("Basic", ["6.11", "6.16", "6.15"]),
        Row("Diluted", ["6.08", "6.13", "6.11"]),
    ]
    result = run([page], sec_settings)
    assert value(result, "eps_diluted") == Decimal("6.08")


def test_negative_eps(sec_settings: Settings) -> None:
    page = [
        "CONSOLIDATED STATEMENTS OF OPERATIONS",
        "(In thousands, except per share data)",
        Years(2024, 2023),
        Row("Total revenues", ["12,345", "11,000"]),
        Row("Net loss", ["(4,567)", "(3,210)"]),
        Row("Diluted net loss per share", ["(0.52)", "(0.40)"]),
        *[Row(f"Line {i}", [f"{i},000", f"{i},500"]) for i in range(1, 9)],
    ]
    result = run([page], sec_settings)
    assert value(result, "net_income") == Decimal(-4_567_000)
    assert value(result, "revenue") == Decimal(12_345_000)


def test_units_from_previous_page(sec_settings: Settings) -> None:
    result = run([balance_page(total_assets_here=False), balance_continuation_page(total_assets_here=True)], sec_settings)
    found = result.fields["total_assets"]
    assert found is not None and found.page_no == 3
    assert found.multiplier == M and found.value == 364_980 * M and found.confidence == 0.95


def test_no_units_caps_confidence_and_warns(sec_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="quorum.extract.rules"):
        result = run([balance_page(units=None)], sec_settings, log_context="packet_id=9 document=4")
    found = result.fields["total_assets"]
    assert found is not None and found.value == Decimal(364_980) and found.multiplier == 1
    assert found.confidence == 0.75
    assert "packet_id=9 document=4" in caplog.text and "total_assets" in caplog.text


def test_bank_without_single_revenue_line(sec_settings: Settings) -> None:
    page = [
        "CONSOLIDATED STATEMENTS OF INCOME",
        "(Dollars in millions, except per share information)",
        Years(2024, 2023, 2022),
        Row("Interest income", ["146,598", "130,262", "72,565"]),
        Row("Interest expense", ["90,551", "73,331", "19,692"]),
        Row("Net interest income", ["56,047", "56,931", "52,873"]),
        Row("Noninterest income", ["45,840", "42,644", "42,488"]),
        Row("Provision for credit losses", ["5,821", "4,394", "2,543"]),
        Row("Noninterest expense", ["66,795", "65,845", "61,438"]),
        Row("Net income", ["27,132", "26,515", "27,528"]),
        "Per common share information",
        Row("Diluted", ["3.21", "3.08", "3.19"]),
    ]
    result = run([page], sec_settings)
    assert result.fields["revenue"] is None
    assert value(result, "net_income") == 27_132 * M
    assert value(result, "eps_diluted") == Decimal("3.21")


def test_bbox_on_the_label_row(sec_settings: Settings) -> None:
    page = balance_page()
    page.insert(6, Row("Memo: assets last reported", pick(TOTAL_ASSETS, (2024, 2023))))  # same value, earlier row
    result = run([page], sec_settings)
    found = result.fields["total_assets"]
    assert found is not None and found.bbox is not None
    pdf = build_pdf([cover_page(), page])
    label = pdf[1].search_for("Total assets")[0]
    memo = pdf[1].search_for("Memo: assets")[0]
    centre = (found.bbox[1] + found.bbox[3]) / 2
    assert label.y0 <= centre <= label.y1
    assert not memo.y0 <= centre <= memo.y1
    assert found.bbox[2] > 400  # the 2024 column, right of the label


def test_fuzzy_label_match(sec_settings: Settings) -> None:
    result = run([income_page(revenue_label="Totalnetsales")], sec_settings)
    found = result.fields["revenue"]
    assert found is not None and found.value == 391_035 * M
    assert found.confidence == 0.75 and found.row_label == "Totalnetsales"


def test_statement_not_found_leaves_fields_none(sec_settings: Settings) -> None:
    result = run([income_page()], sec_settings)
    assert result.fields["total_assets"] is None and result.fields["operating_cash_flow"] is None
    assert result.fields["revenue"] is not None


# --------------------------------------------------------------------------- units of the matching


ENTRIES = (LabelEntry("net income attributable to", True), LabelEntry("net income", False))


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("net income", (EXACT, 1)),
        ("net income attributable to acme", (EXACT, 0)),
        ("net incomes", (FUZZY, 1)),
        ("net income attributable to", (EXACT, 0)),
        ("operating income", None),
        ("", None),
    ],
)
def test_match_label(label: str, expected: tuple[int, int] | None) -> None:
    assert match_label(label, ENTRIES) == expected


def test_choose_column() -> None:
    assert choose_column(ParsedTable(), 2024) is None
    table = ParsedTable(column_centres=[1.0, 2.0, 3.0], column_years={0: 2022, 1: 2023, 2: 2024})
    assert choose_column(table, 2024) == (2, True)
    assert choose_column(table, 2030) == (2, False)
    assert choose_column(table, None) == (2, False)
    assert choose_column(ParsedTable(column_centres=[1.0, 2.0]), 2024) == (0, False)
    assert choose_column(ParsedTable(column_centres=[1.0, 2.0]), 2024, {0: 2023, 1: 2024}) == (1, True)


def test_row_labels_config_loads(sec_settings: Settings) -> None:
    labels = load_row_labels(sec_settings.paths.field_concepts)
    assert set(labels) == {
        "revenue",
        "net_income",
        "eps_diluted",
        "total_assets",
        "cash_and_equivalents",
        "operating_cash_flow",
    }
    assert LabelEntry("total assets", False) in labels["total_assets"]


def test_row_labels_missing_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "field_concepts.yaml"
    path.write_text("fields: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="row_labels"):
        load_row_labels(path)


# --------------------------------------------------------------------------- real layouts (train-split tuning)


def _income(rows: list) -> list:
    return ["CONSOLIDATED STATEMENTS OF INCOME", "(Millions, except per share amounts)", Years(2024, 2023, 2022),
            Row("Total revenues", ["391,035", "383,285", "394,328"]), *rows,
            *[Row(f"Expense line {i}", [f"{i},111", f"{i},222", f"{i},333"]) for i in range(1, 6)]]


@pytest.mark.parametrize(
    "rows",
    [
        ["EARNINGS PER SHARE", Row("- Basic", ["9.76", "11.40", "18.36"]), Row("- Diluted", ["9.72", "11.36", "18.28"])],
        ["Earnings per share", Row("Assuming dilution", ["9.72", "3.30", "3.10"])],  # NEE
        ["Earnings per share", Row("Basic and Diluted", ["9.72", "3.30", "3.10"])],  # DUK
        [Row("Earnings per Common Share Assuming Dilution Attributable to Acme", ["9.72", "6.74", "1.51"])],  # MRK
        ["Earnings per common share—diluted",  # PFE: a diluted heading, then the rows under it
         Row("Income attributable to Acme common shareholders", ["9.72", "0.37", "5.47"])],
    ],
)
def test_eps_diluted_wordings(rows: list, sec_settings: Settings) -> None:
    assert value(run([_income(rows)], sec_settings), "eps_diluted") == Decimal("9.72")


def test_eps_prefers_net_income_row_over_continuing_operations(sec_settings: Settings) -> None:  # OXY
    rows = ["PER COMMON SHARE",
            Row("Income from continuing operations—diluted", ["2.26", "3.90", "11.40"]),
            Row("Discontinued operations—diluted", ["0.18", "0.00", "0.00"]),
            Row("Net income attributable to common stockholders—diluted", ["2.44", "3.90", "11.40"])]
    assert value(run([_income(rows)], sec_settings), "eps_diluted") == Decimal("2.44")


def test_net_income_to_common_stockholders_excluded(sec_settings: Settings) -> None:  # OXY
    rows = [Row("NET INCOME", ["3,078", "4,696", "13,304"]),
            Row("Preferred stock dividends", ["(701)", "(734)", "(1,040)"]),
            Row("NET INCOME ATTRIBUTABLE TO COMMON STOCKHOLDERS", ["2,377", "3,962", "12,264"])]
    assert value(run([_income(rows)], sec_settings), "net_income") == 3_078 * M


def test_net_income_loss_attributable_to_company(sec_settings: Settings) -> None:  # CVX, INTC
    rows = [Row("Net Income (Loss)", ["12,485", "21,411", "35,608"]),
            Row("Net Income (Loss) Attributable to Acme Corporation", ["12,299", "21,369", "35,465"])]
    assert value(run([_income(rows)], sec_settings), "net_income") == 12_299 * M


def test_label_with_a_note_reference(sec_settings: Settings) -> None:  # JNJ, LLY
    page = balance_page()
    page[page.index(next(r for r in page if isinstance(r, Row) and r.label.startswith("Cash")))] = Row(
        "Cash and cash equivalents (Notes 1 and 2)", ["29,943", "29,965"]
    )
    assert value(run([page], sec_settings), "cash_and_equivalents") == 29_943 * M


def test_unlabelled_total_assets_before_liabilities(sec_settings: Settings) -> None:  # MRK
    page = [line for line in balance_page() if not (isinstance(line, Row) and line.label == "Total assets")]
    page += [Row("", pick(TOTAL_ASSETS, (2024, 2023))), "Liabilities and Equity", Row("Accounts payable", ["1", "2"])]
    found = run([page], sec_settings).fields["total_assets"]
    assert found is not None and found.value == 364_980 * M and found.confidence == 0.75


def test_unlabelled_total_assets_with_liabilities_on_next_page(sec_settings: Settings) -> None:  # ABT
    first = [line for line in balance_page() if not (isinstance(line, Row) and line.label == "Total assets")]
    first += [Row("", pick(TOTAL_ASSETS, (2024, 2023))), "44"]  # the total, then the page number
    second = ["Table of Contents", "Acme Corporation", "CONSOLIDATED BALANCE SHEETS (continued)", "(In millions)",
              Years(2024, 2023), "Liabilities and Shareholders' Investment",
              *balance_continuation_page()[2:]]
    found = run([first, second], sec_settings).fields["total_assets"]
    assert found is not None and found.value == 364_980 * M and found.page_no == 2


def test_unlabelled_row_not_before_liabilities_is_ignored(sec_settings: Settings) -> None:
    page = [line for line in balance_page() if not (isinstance(line, Row) and line.label == "Total assets")]
    page += [Row("", pick(TOTAL_ASSETS, (2024, 2023))), Row("Goodwill", ["1", "2"])]
    assert run([page], sec_settings).fields["total_assets"] is None


def test_choose_column_prefers_the_fuller_column_under_one_year() -> None:  # JNJ
    table = ParsedTable(column_centres=[159.0, 500.0, 559.0], column_years={0: 2024, 1: 2024, 2: 2023},
                        column_counts=[3, 40, 40])
    assert choose_column(table, 2024) == (1, True)


def test_revenue_bank_single_total(sec_settings: Settings) -> None:  # BAC
    page = ["CONSOLIDATED STATEMENT OF INCOME", "(Dollars in millions)", Years(2024, 2023, 2022),
            Row("Net interest income", ["56,060", "56,931", "52,462"]),
            Row("Total noninterest income", ["45,827", "41,256", "42,488"]),
            Row("Total revenue, net of interest expense", ["101,887", "98,187", "94,950"]),
            *[Row(f"Expense line {i}", [f"{i},111", f"{i},222", f"{i},333"]) for i in range(1, 6)],
            Row("Net income", ["27,132", "26,515", "27,528"])]
    assert value(run([page], sec_settings), "revenue") == 101_887 * M
