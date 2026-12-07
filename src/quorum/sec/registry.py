"""Company registry: tickers, CIKs and sectors."""

from __future__ import annotations

import csv
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from quorum.db.models import Company
from quorum.db.repo import upsert_rows
from quorum.sec.client import SecClient, pad_cik

logger = logging.getLogger(__name__)

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


class UniverseError(ValueError):
    """config/companies.csv is malformed or names tickers we cannot resolve."""


@dataclass(frozen=True)
class ParsedRegistry:
    companies: list[dict[str, str]]  # one row per CIK: cik, ticker (first listed), name
    ticker_to_cik: dict[str, str] = field(default_factory=dict)  # every ticker in the file


@dataclass(frozen=True)
class RegistryResult:
    companies_written: int
    ticker_to_cik: dict[str, str]


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def parse_company_tickers(data: Mapping[str, Any]) -> ParsedRegistry:
    """Parse company_tickers.json ({"0": {"cik_str", "ticker", "title"}, ...}) in key order.

    companies keeps the first ticker per CIK; ticker_to_cik maps every ticker (first CIK wins on clashes).
    """
    companies: dict[str, dict[str, str]] = {}
    ticker_to_cik: dict[str, str] = {}
    for key in sorted(data, key=int):
        entry = data[key]
        cik = pad_cik(entry["cik_str"])
        ticker = _normalize_ticker(entry["ticker"])
        ticker_to_cik.setdefault(ticker, cik)
        if cik not in companies:
            companies[cik] = {"cik": cik, "ticker": ticker, "name": entry["title"].strip()}
    return ParsedRegistry(companies=list(companies.values()), ticker_to_cik=ticker_to_cik)


def load_registry(client: SecClient, session: Session) -> RegistryResult:
    """Fetch the SEC ticker registry and upsert every company. Leaves sic/sector/in_universe alone."""
    parsed = parse_company_tickers(client.get_json(COMPANY_TICKERS_URL, "registry"))
    now = datetime.now(UTC)
    rows = [{**row, "updated_at": now} for row in parsed.companies]
    written = upsert_rows(
        session, Company, rows, conflict_cols=["cik"], update_cols=["ticker", "name", "updated_at"]
    )
    session.flush()
    logger.info("Registry: %d companies upserted, %d tickers known", written, len(parsed.ticker_to_cik))
    return RegistryResult(companies_written=written, ticker_to_cik=parsed.ticker_to_cik)


def read_universe_csv(csv_path: Path) -> dict[str, str]:
    """Read ticker,sector rows into {TICKER: sector}."""
    try:
        with csv_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or not {"ticker", "sector"} <= set(reader.fieldnames):
                raise UniverseError(f"{csv_path} must have a 'ticker,sector' header, got {reader.fieldnames}")
            universe: dict[str, str] = {}
            for line_no, row in enumerate(reader, start=2):
                ticker = _normalize_ticker(row["ticker"] or "")
                sector = (row["sector"] or "").strip()
                if not ticker or not sector:
                    raise UniverseError(f"{csv_path} line {line_no}: ticker and sector are both required")
                if ticker in universe:
                    raise UniverseError(f"{csv_path} line {line_no}: duplicate ticker {ticker}")
                universe[ticker] = sector
    except FileNotFoundError as exc:
        raise UniverseError(f"Universe file not found: {csv_path}") from exc
    return universe


def mark_universe(session: Session, csv_path: Path, ticker_to_cik: Mapping[str, str]) -> int:
    """Make companies.in_universe/sector match csv_path exactly. Validates everything before writing.

    Tickers resolve through the full registry map, so a CSV ticker that is not the first-listed ticker
    for its CIK (e.g. "BAC" behind "BAC-PB") still resolves; universe companies get the CSV ticker.
    """
    universe = read_universe_csv(csv_path)

    missing = sorted(t for t in universe if t not in ticker_to_cik)
    if missing:
        raise UniverseError(
            f"Tickers not found in the SEC registry: {', '.join(missing)}. "
            f"Run load_registry first or fix {csv_path}."
        )

    cik_by_ticker = {t: ticker_to_cik[t] for t in universe}
    by_cik: dict[str, list[str]] = {}
    for ticker, cik in cik_by_ticker.items():
        by_cik.setdefault(cik, []).append(ticker)
    shared = sorted("/".join(ts) for ts in by_cik.values() if len(ts) > 1)
    if shared:
        raise UniverseError(f"{csv_path} lists the same company more than once: {', '.join(shared)}")

    companies = {c.cik: c for c in session.scalars(select(Company).where(Company.cik.in_(by_cik))).all()}
    not_loaded = sorted(t for t, cik in cik_by_ticker.items() if cik not in companies)
    if not_loaded:
        raise UniverseError(
            f"Companies for these tickers are not in the database: {', '.join(not_loaded)}. "
            "Run load_registry first."
        )

    session.execute(update(Company).values(in_universe=False, sector=None))
    for ticker, cik in cik_by_ticker.items():
        company = companies[cik]
        company.in_universe = True
        company.sector = universe[ticker]
        company.ticker = ticker
    session.flush()
    logger.info("Universe: %d companies marked from %s", len(cik_by_ticker), csv_path)
    return len(cik_by_ticker)
