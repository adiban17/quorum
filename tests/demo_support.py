"""A tiny project for demo-seed, query and UI tests: settings files, rendered PDFs, a source DB, a demo DB."""

from __future__ import annotations

import importlib
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType

import pymupdf

from conftest import write_rendered_dataset
from quorum.config import PROJECT_ROOT, Settings, load_settings
from quorum.db.models import Company, SecFiling, XbrlFact
from quorum.db.session import get_session, init_db, make_engine
from quorum.demo.seed import SeedResult, build_demo_db
from quorum.simulator.files import doc_sort_key, write_jsonl
from quorum.simulator.packets import manifest_path
from quorum.simulator.render import rendered_path

SECTORS = {
    "Technology": ["TCA", "TCB", "TCC"],
    "Financials": ["BKA", "BKB", "BKC"],
    "Healthcare": ["HCA", "HCB", "HCC"],
}
N_PACKETS = 16
NOW = datetime(2026, 3, 10, 15, 30, tzinfo=UTC)
REPORT_DATE = date(2024, 6, 30)
OUTSIDER_CIK = "0000999999"

# Values printed on the crafted 10-K statement pages (in millions) and filed in XBRL (in USD).
TENK_VALUES = {
    "Revenues": ("USD", True, 391_035e6, "Total net sales", "391,035"),
    "NetIncomeLoss": ("USD", True, 93_736e6, "Net income", "93,736"),
    "EarningsPerShareDiluted": ("USD/shares", True, 6.08, "Diluted", "6.08"),
    "Assets": ("USD", False, 364_980e6, "Total assets", "364,980"),
    "CashAndCashEquivalentsAtCarryingValue": ("USD", False, 29_943e6, "Cash and cash equivalents", "29,943"),
    "NetCashProvidedByUsedInOperatingActivities": (
        "USD", True, 118_254e6, "Net cash provided by operating activities", "118,254",
    ),
}
STATEMENT_PAGES = (
    ("CONSOLIDATED STATEMENTS OF OPERATIONS", ["Revenues", "NetIncomeLoss", "EarningsPerShareDiluted"]),
    ("CONSOLIDATED BALANCE SHEETS", ["CashAndCashEquivalentsAtCarryingValue", "Assets"]),
    ("CONSOLIDATED STATEMENTS OF CASH FLOWS", ["NetCashProvidedByUsedInOperatingActivities"]),
)


@dataclass
class DemoProject:
    root: Path
    settings: Settings
    source_db: Path
    demo_db: Path
    result: SeedResult


def write_statement_pdf(path: Path, ticker: str) -> int:
    """A 3-page 10-K main: income statement, balance sheet, cash flows, each a numbers table."""
    doc = pymupdf.open()
    for heading, concepts in STATEMENT_PAGES:
        page = doc.new_page(width=612, height=792)
        lines = [f"{ticker} Corp", heading, "(In millions, except per-share amounts)", "Years ended June 30"]
        for concept in concepts:
            _, _, _, label, printed = TENK_VALUES[concept]
            lines.append(f"{label}    {printed}    {printed[:-1]}1")
        lines += [f"Other line {k}    {k + 11},{k + 100:03d}    {k + 21},{k + 200:03d}" for k in range(1, 13)]
        for number, line in enumerate(lines):
            page.insert_text((50, 60 + 14 * number), line, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return 3


def make_project(root: Path) -> Settings:
    """A project root with .env, config/ (copies of the real settings, analysts and field concepts)."""
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / ".env").write_text('SEC_USER_AGENT="Test User test@example.com"\nMAIL_USER=a@example.com\n')
    for name in ("settings.yaml", "analysts.csv", "field_concepts.yaml"):
        shutil.copy(PROJECT_ROOT / "config" / name, root / "config" / name)
    return load_settings(root / ".env", root / "config" / "settings.yaml", root)


def write_dataset(settings: Settings) -> list[dict]:
    """conftest's rendered dataset, with every 10-K main replaced by a 3-page statement PDF."""
    rows = write_rendered_dataset(settings, SECTORS)
    for row in rows:
        if row["is_main"] and row["form"] == "10-K":
            row["page_count"] = write_statement_pdf(settings.paths.pdf_dir / row["pdf_path"], row["ticker"])
    write_jsonl(rendered_path(settings), rows, sort_key=doc_sort_key)
    return rows


def write_source_db(settings: Settings, rows: list[dict]) -> Path:
    """The "real" database: universe companies, filings and XBRL facts, plus one non-universe company."""
    db_path = settings.paths.db_path
    engine = make_engine(db_path)
    init_db(engine)
    with get_session(engine) as session:
        seen: set[str] = set()
        for row in rows:
            if row["cik"] not in seen:
                seen.add(row["cik"])
                session.add(
                    Company(cik=row["cik"], ticker=row["ticker"], name=f"{row['ticker']} Corp",
                            sector=row["sector"], in_universe=True)
                )
        session.add(Company(cik=OUTSIDER_CIK, ticker="OUT", name="Outsider Inc", in_universe=False))
        session.flush()
        filings = {(r["cik"], r["accession"], r["form"]) for r in rows}
        for cik, accession, form in sorted(filings):
            session.add(
                SecFiling(accession=accession, cik=cik, form=form, filing_date=date(2024, 8, 1),
                          report_date=REPORT_DATE, primary_doc="main.htm")
            )
            if form not in ("10-K", "10-Q"):
                continue
            start = date(2023, 7, 1) if form == "10-K" else date(2024, 4, 1)
            for concept, (unit, duration, value, _, _) in TENK_VALUES.items():
                session.add(
                    XbrlFact(cik=cik, taxonomy="us-gaap", concept=concept, unit=unit,
                             start=start if duration else None, end=REPORT_DATE, val=value, accn=accession,
                             fy=2024, fp="FY" if form == "10-K" else "Q4", form=form, filed=date(2024, 8, 1))
                )
        session.add(
            XbrlFact(cik=OUTSIDER_CIK, taxonomy="us-gaap", concept="Assets", unit="USD", start=None,
                     end=REPORT_DATE, val=1.0, accn="0000999999-24-000001", form="10-K", filed=date(2024, 8, 1))
        )
    engine.dispose()
    return db_path


def prepare_project(root: Path) -> tuple[Settings, Path]:
    """Everything the seed reads: settings files, rendered PDFs, the source DB, and a decoy manifest.jsonl."""
    settings = make_project(root)
    rows = write_dataset(settings)
    source_db = write_source_db(settings, rows)
    decoy = manifest_path(settings)  # the seed must never open this
    decoy.parent.mkdir(parents=True, exist_ok=True)
    decoy.write_text('{"decoy": true}\n')
    return settings, source_db


def seed_project(root: Path, settings: Settings, source_db: Path, n_packets: int = N_PACKETS) -> DemoProject:
    demo_db = root / "demo" / "demo.db"
    result = build_demo_db(demo_db, settings, n_packets=n_packets, now=NOW)
    return DemoProject(root, settings, source_db, demo_db, result)


def build_demo_project(root: Path, n_packets: int = N_PACKETS) -> DemoProject:
    settings, source_db = prepare_project(root)
    return seed_project(root, settings, source_db, n_packets)


APP_DIR = PROJECT_ROOT / "app"


def app_import(name: str) -> ModuleType:
    """Import a module from app/ (e.g. "components.status_chips"), putting app/ on sys.path first."""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(1, str(APP_DIR))
    return importlib.import_module(name)


def copy_db(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)
    return dst
