"""Synthetic 10-K PDFs for the extraction and statement-page tests (PyMuPDF, written in memory or to tmp_path).

A page is a list of items, drawn top to bottom LINE_STEP points apart:
  "text"                          -> a left-aligned line
  Row("label", ["1,234", "(56)"])  -> a label at LABEL_X and values right-aligned at COLUMN_RIGHTS
  Years(2024, 2023)                -> header years right-aligned at COLUMN_RIGHTS
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pymupdf
from sqlalchemy.orm import Session

PAGE_WIDTH, PAGE_HEIGHT = 612, 792
LABEL_X = 72
COLUMN_RIGHTS = (420, 490, 560)
TOP_Y = 60
LINE_STEP = 14
FONT, SIZE = "helv", 9

CURRENT, PRIOR, EARLIER = 2024, 2023, 2022
YEARS3 = (CURRENT, PRIOR, EARLIER)
PERIOD_END = "2024-09-28"
UNITS = "(In millions, except per-share amounts)"

# The 10-K's figures (in millions, EPS in dollars): (2024, 2023, 2022).
REVENUE = ("391,035", "383,285", "394,328")
NET_INCOME = ("93,736", "96,995", "99,803")
EPS_DILUTED = ("6.08", "6.13", "6.11")
TOTAL_ASSETS = ("364,980", "352,583", "352,755")
CASH = ("29,943", "29,965", "23,646")
OPERATING_CF = ("118,254", "110,543", "122,151")

# The same figures as SEC XBRL would hold them (full dollars).
SEC_VALUES = {
    "revenue": 391_035e6,
    "net_income": 93_736e6,
    "eps_diluted": 6.08,
    "total_assets": 364_980e6,
    "cash_and_equivalents": 29_943e6,
    "operating_cash_flow": 118_254e6,
}


@dataclass(frozen=True)
class Row:
    label: str
    values: Sequence[str] = ()


@dataclass(frozen=True)
class Years:
    years: Sequence[int]

    def __init__(self, *years: int) -> None:
        object.__setattr__(self, "years", years)


Item = str | Row | Years
PageSpec = list[Item]


def _right(page: pymupdf.Page, text: str, right: float, y: float) -> None:
    page.insert_text((right - pymupdf.get_text_length(text, fontname=FONT, fontsize=SIZE), y), text, fontname=FONT, fontsize=SIZE)


def draw_page(page: pymupdf.Page, items: PageSpec) -> None:
    y = TOP_Y
    for item in items:
        if isinstance(item, str):
            if item:
                page.insert_text((LABEL_X, y), item, fontname=FONT, fontsize=SIZE)
        elif isinstance(item, Row):
            if item.label:
                page.insert_text((LABEL_X, y), item.label, fontname=FONT, fontsize=SIZE)
            for value, right in zip(item.values, COLUMN_RIGHTS, strict=False):
                if value:
                    _right(page, value, right, y)
        else:
            for year, right in zip(item.years, COLUMN_RIGHTS, strict=False):
                _right(page, str(year), right, y)
        y += LINE_STEP


def build_pdf(pages: Sequence[PageSpec]) -> pymupdf.Document:
    doc = pymupdf.open()
    for items in pages:
        draw_page(doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT), items)
    return pymupdf.open("pdf", doc.tobytes())  # reopened, so text extraction sees a saved file


def save_pdf(path: Path, pages: Sequence[PageSpec]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with build_pdf(pages) as doc:
        doc.save(path)
    return path


# --------------------------------------------------------------------------- page builders


def cover_page(name: str = "ACME CORPORATION", period: str = "September 28, 2024") -> PageSpec:
    return [
        "UNITED STATES",
        "SECURITIES AND EXCHANGE COMMISSION",
        "Washington, D.C. 20549",
        "FORM 10-K",
        "ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d) OF THE SECURITIES EXCHANGE ACT OF 1934",
        f"For the fiscal year ended {period}",
        "Commission File Number: 001-36743",
        "",
        name,
        "(Exact name of registrant as specified in its charter)",
        "California 94-2404110",
    ]


def tenq_cover_page(name: str = "ACME CORPORATION", period: str = "June 29, 2024") -> PageSpec:
    return [
        "UNITED STATES",
        "SECURITIES AND EXCHANGE COMMISSION",
        "Washington, D.C. 20549",
        "FORM 10-Q",
        "QUARTERLY REPORT PURSUANT TO SECTION 13 OR 15(d) OF THE SECURITIES EXCHANGE ACT OF 1934",
        f"For the quarterly period ended {period}",
        "Commission File Number: 001-36743",
        "",
        name,
        "(Exact name of registrant as specified in its charter)",
        "California 94-2404110",
    ]


def eightk_cover_page(name: str = "ACME CORPORATION", reported: str = "October 31, 2024") -> PageSpec:
    return [
        "UNITED STATES",
        "SECURITIES AND EXCHANGE COMMISSION",
        "Washington, D.C. 20549",
        "FORM 8-K",
        "CURRENT REPORT",
        "Pursuant to Section 13 or 15(d) of the Securities Exchange Act of 1934",
        f"Date of Report (Date of earliest event reported): {reported}",
        name,
        "(Exact name of registrant as specified in its charter)",
        "California 001-36743 94-2404110",
    ]


def toc_page() -> PageSpec:
    return [
        "TABLE OF CONTENTS",
        "Part I",
        "Item 1. Business 1",
        "Item 1A. Risk Factors 5",
        "Item 2. Properties 17",
        "Item 7. Management's Discussion and Analysis 20",
        "Item 8. Financial Statements and Supplementary Data 28",
        "Part II",
        "Item 9. Changes in and Disagreements with Accountants 60",
    ]


def text_page(*lines: str) -> PageSpec:
    return ["Table of Contents", *lines]


def pick(values: Sequence[str], years: Sequence[int]) -> list[str]:
    """The values for the printed column years (values are given for 2024, 2023, 2022); no years = as given."""
    if not years:
        return list(values)
    return [values[YEARS3.index(year)] for year in years]


def income_page(
    years: tuple[int, ...] = YEARS3,
    title: str = "CONSOLIDATED STATEMENTS OF OPERATIONS",
    units: str | None = UNITS,
    revenue_label: str = "Total net sales",
    extra_rows: Sequence[Row] = (),
) -> PageSpec:
    """An income statement; values follow the order of years (current first unless years says otherwise)."""
    items: PageSpec = ["Table of Contents", "ACME CORPORATION", title]
    if units:
        items.append(units)
    if years:
        items.append(Years(*years))
    items += [
        "Net sales:",
        Row("Products", pick(("294,866", "298,085", "316,199"), years)),
        Row("Services", pick(("96,169", "85,200", "78,129"), years)),
        Row(revenue_label, pick(REVENUE, years)),
        Row("Cost of sales", pick(("210,352", "214,137", "223,546"), years)),
        Row("Operating income", pick(("123,216", "114,301", "119,437"), years)),
        *extra_rows,
        Row("Net income", pick(NET_INCOME, years)),
        "Earnings per share:",
        Row("Basic", pick(("6.11", "6.16", "6.15"), years)),
        Row("Diluted", pick(EPS_DILUTED, years)),
        "Shares used in computing earnings per share:",
        Row("Basic", pick(("15,343,783", "15,744,231", "16,215,963"), years)),
        Row("Diluted", pick(("15,408,095", "15,812,547", "16,325,819"), years)),
        "See accompanying Notes to Consolidated Financial Statements.",
    ]
    return items


BALANCE_YEARS = (CURRENT, PRIOR)


def balance_page(units: str | None = "(In millions)", total_assets_here: bool = True) -> PageSpec:
    items: PageSpec = ["Table of Contents", "ACME CORPORATION", "CONSOLIDATED BALANCE SHEETS"]
    if units:
        items.append(units)
    items += [
        Years(*BALANCE_YEARS),
        "ASSETS:",
        Row("Cash and cash equivalents", pick(CASH, BALANCE_YEARS)),
        Row("Marketable securities", ["35,228", "31,590"]),
        Row("Accounts receivable", ["33,410", "29,508"]),
        Row("Vendor receivables", ["32,833", "31,477"]),
        Row("Inventories", ["7,286", "6,331"]),
        Row("Other current assets", ["14,287", "14,695"]),
        Row("Total current assets", ["152,987", "143,566"]),
        Row("Non-current securities", ["91,479", "100,544"]),
        Row("Property and equipment", ["45,680", "43,715"]),
        Row("Other non-current assets", ["74,834", "64,758"]),
        Row("Total non-current assets", ["211,993", "209,017"]),
    ]
    if total_assets_here:
        items.append(Row("Total assets", pick(TOTAL_ASSETS, BALANCE_YEARS)))
    return items


def balance_continuation_page(total_assets_here: bool = False) -> PageSpec:
    items: PageSpec = ["Table of Contents", "LIABILITIES AND SHAREHOLDERS' EQUITY:"]
    if total_assets_here:
        items.append(Row("Total assets", pick(TOTAL_ASSETS, BALANCE_YEARS)))
    items += [
        Row("Accounts payable", ["68,960", "62,611"]),
        Row("Other current liabilities", ["78,304", "58,829"]),
        Row("Deferred revenue", ["8,249", "8,061"]),
        Row("Commercial paper", ["9,967", "5,985"]),
        Row("Term debt, current", ["10,912", "9,822"]),
        Row("Total current liabilities", ["176,392", "145,308"]),
        Row("Term debt", ["85,750", "95,281"]),
        Row("Other liabilities", ["45,888", "49,848"]),
        Row("Total liabilities", ["308,030", "290,437"]),
        Row("Total equity", ["56,950", "62,146"]),
        Row("Total liabilities and equity", pick(TOTAL_ASSETS, BALANCE_YEARS)),
    ]
    return items


def cash_flow_page(title: str = "CONSOLIDATED STATEMENTS OF CASH FLOWS") -> PageSpec:
    return [
        "Table of Contents",
        "ACME CORPORATION",
        title,
        "(In millions)",
        Years(*YEARS3),
        "Operating activities:",
        Row("Net income", list(NET_INCOME)),
        Row("Depreciation", ["11,445", "11,519", "11,104"]),
        Row("Share-based compensation", ["11,688", "10,833", "9,038"]),
        Row("Deferred income taxes", ["(3,744)", "(6,059)", "895"]),
        Row("Other", ["(2,266)", "(2,227)", "1,006"]),
        Row("Accounts receivable", ["(3,651)", "(1,688)", "(1,823)"]),
        Row("Cash generated by operating activities", list(OPERATING_CF)),
        "Investing activities:",
        Row("Purchases of securities", ["(48,656)", "(29,513)", "(76,923)"]),
        Row("Cash used in investing activities", ["2,935", "3,705", "(22,354)"]),
        Row("Cash, end of year", ["29,943", "30,737", "24,977"]),
    ]


def notes_page() -> PageSpec:
    return [
        "Table of Contents",
        "Notes to Consolidated Financial Statements",
        "Note 1 - Summary of Significant Accounting Policies",
        "The Company designs, manufactures and markets smartphones and personal computers.",
    ]


def index_page() -> PageSpec:
    return [
        "INDEX TO CONSOLIDATED FINANCIAL STATEMENTS",
        "Consolidated Statements of Operations 28",
        "Consolidated Balance Sheets 30",
        "Consolidated Statements of Cash Flows 32",
        "Notes to Consolidated Financial Statements 33",
    ]


def tenk_pages() -> list[PageSpec]:
    """A small 10-K: cover, TOC, MD&A text, index, income, balance (2 pages), cash flow, notes.
    Statements are on pages 5, 6-7 and 8 (1-based)."""
    return [
        cover_page(),
        toc_page(),
        text_page("Item 7. Management's Discussion and Analysis", "Net sales increased 2% during 2024."),
        index_page(),
        income_page(),
        balance_page(),
        balance_continuation_page(),
        cash_flow_page(),
        notes_page(),
    ]


def filler_page(label: str = "8-K") -> PageSpec:
    return [f"FORM {label}", "CURRENT REPORT", "Item 2.02 Results of Operations and Financial Condition"]


# --------------------------------------------------------------------------- database rows (tmp DBs only)

CIK = "0000320193"
ACCESSION = "0000320193-24-000123"
FY_START, FY_END = date(2023, 10, 1), date(2024, 9, 28)
SEC_CONCEPTS = {
    "revenue": "Revenues",
    "net_income": "NetIncomeLoss",
    "eps_diluted": "EarningsPerShareDiluted",
    "total_assets": "Assets",
    "cash_and_equivalents": "CashAndCashEquivalentsAtCarryingValue",
    "operating_cash_flow": "NetCashProvidedByUsedInOperatingActivities",
}
INSTANT_FIELDS = {"total_assets", "cash_and_equivalents"}


def add_acme(session: Session, cik: str = CIK, accession: str = ACCESSION, name: str = "Acme Corporation",
             ticker: str = "ACME", values: dict[str, float] | None = None) -> None:
    """A company, its 10-K filing for FY_END and the six XBRL facts (SEC_VALUES unless values are given)."""
    from reconcile_support import add_company, add_fact, add_filing

    add_company(session, cik, name, ticker=ticker, sector="Technology")
    add_filing(session, accession, cik, "10-K", FY_END, date(2024, 11, 1))
    for field_name, val in (values or SEC_VALUES).items():
        add_fact(
            session,
            cik,
            SEC_CONCEPTS[field_name],
            val,
            FY_END,
            accession,
            start=None if field_name in INSTANT_FIELDS else FY_START,
            unit="USD/shares" if field_name == "eps_diluted" else "USD",
        )


def packet_document(session: Session, settings, doc_type: str = "10-K", subdir: str = "1", filler: int = 2):
    """A Document over a synthetic packet in data_dir/inbox/<subdir>: `filler` 8-K pages, then the 9-page 10-K
    of tenk_pages() (so the 10-K starts on packet page filler + 1)."""
    from quorum.paths import to_data_rel
    from reconcile_support import add_document

    pages = [*(filler_page() for _ in range(filler)), *tenk_pages()]
    path = save_pdf(Path(settings.paths.data_dir) / "inbox" / subdir / "1_scan.pdf", pages)
    document = add_document(session, doc_type)
    document.packet.path = to_data_rel(path, settings)
    document.packet.page_count = len(pages)
    document.start_page, document.end_page = filler + 1, len(pages)
    session.flush()
    return document


# --------------------------------------------------------------------------- eval datasets (tmp only)


@dataclass(frozen=True)
class TenkSpec:
    """One FULL packet holding a 10-K (pages) followed by a one-page EX-21."""

    packet_id: str
    split: str
    ticker: str
    cik: str
    accession: str
    pages: Sequence[PageSpec]
    rendered_pages: int | None = None  # page count of the rendered 10-K PDF; None = same as pages


def write_eval_dataset(settings, specs: Sequence[TenkSpec]) -> None:
    """manifest.jsonl + packet PDFs in packets_dir, and rendered.jsonl + rendered 10-K PDFs in pdf_dir."""
    from quorum.simulator.files import write_jsonl
    from quorum.simulator.packets import KIND_FULL, manifest_path
    from quorum.simulator.render import RENDER_VERSION, rendered_path

    entries, rendered = [], []
    for spec in specs:
        pages = [*spec.pages, ["EXHIBIT 21", "Subsidiaries of the Registrant"]]
        file = f"pdf/{spec.packet_id}.pdf"
        save_pdf(settings.paths.packets_dir / file, pages)
        common = {"cik": spec.cik, "ticker": spec.ticker, "accession": spec.accession, "form": "10-K",
                  "report_date": FY_END.isoformat()}
        n = len(spec.pages)
        entries.append({
            "packet_id": spec.packet_id, "file": file, "attachment_name": "scan0001.pdf", "sha256": "0" * 64,
            "kind": KIND_FULL, "split": spec.split, "page_count": n + 1, "size_mb": 0.01,
            "render_version": RENDER_VERSION,
            "docs": [
                {"start_page": 1, "end_page": n, "doc_type": "10-K", "raw_type": "10-K", **common},
                {"start_page": n + 1, "end_page": n + 1, "doc_type": "EX-21", "raw_type": "EX-21", **common},
            ],
        })
        relative = f"{spec.accession}/001_10-K.pdf"
        rendered_count = spec.rendered_pages or n
        rendered_pages = list(spec.pages)[:rendered_count] + [["extra page"]] * max(0, rendered_count - n)
        save_pdf(settings.paths.pdf_dir / relative, rendered_pages)
        rendered.append({
            **common, "sector": "Technology", "sequence": 1, "doc_type": "10-K", "raw_type": "10-K",
            "filename": "acme-10k.htm", "path": f"{spec.accession}/001_10-K_acme-10k.htm", "is_main": True,
            "pdf_path": relative, "page_count": rendered_count, "status": "ok", "error": None, "render_version": RENDER_VERSION,
        })
    write_jsonl(manifest_path(settings), entries)
    if not rendered_path(settings).exists() or rendered:
        write_jsonl(rendered_path(settings), rendered)


def write_labels(settings, rows: Sequence[tuple[str, str, str, str]]) -> Path:
    import csv

    path = Path(settings.paths.data_dir) / "labels" / "statement_pages.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ticker", "accession", "statement", "pages"])
        writer.writerows(rows)
    return path
