"""Fetch and parse SEC submissions (filing history) per company."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from quorum.db.models import Company, SecFiling
from quorum.db.repo import upsert_rows
from quorum.sec.client import SecClient, pad_cik

logger = logging.getLogger(__name__)

SUBMISSIONS_BASE = "https://data.sec.gov/submissions/"

# Overflow pages are fetched when recent filings are thin on annual/quarterly reports
# (banks file thousands of prospectuses), until both counts reach the target or pages run out.
OVERFLOW_TRIGGER = 2
OVERFLOW_TARGET = 3

_ARRAY_KEYS = ("accessionNumber", "form", "filingDate", "reportDate", "primaryDocument")


@dataclass(frozen=True)
class FilingRow:
    accession: str
    form: str
    filing_date: date
    report_date: date | None
    primary_doc: str


@dataclass(frozen=True)
class SyncResult:
    cik: str
    filings_written: int
    ten_k_count: int
    ten_q_count: int
    pages_fetched: int


def submissions_url(cik: int | str) -> str:
    return f"{SUBMISSIONS_BASE}CIK{pad_cik(cik)}.json"


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def parse_filing_rows(block: Mapping[str, Any]) -> list[FilingRow]:
    """Zip the parallel arrays of filings.recent (or an overflow page) into rows, in order."""
    arrays = [block.get(key, []) for key in _ARRAY_KEYS]
    try:
        zipped = list(zip(*arrays, strict=True))
    except ValueError as exc:
        lengths = {key: len(arr) for key, arr in zip(_ARRAY_KEYS, arrays, strict=True)}
        raise ValueError(f"Submissions arrays have different lengths: {lengths}") from exc
    rows = []
    for accession, form, filing_date, report_date, primary_doc in zipped:
        report = _blank_to_none(report_date)
        rows.append(
            FilingRow(
                accession=accession.strip(),
                form=form.strip(),
                filing_date=date.fromisoformat(filing_date),
                report_date=date.fromisoformat(report) if report else None,
                primary_doc=(primary_doc or "").strip(),
            )
        )
    return rows


def count_forms(rows: Iterable[FilingRow]) -> tuple[int, int]:
    """Return (number of 10-K rows, number of 10-Q rows). Amendments are not counted."""
    ten_k = ten_q = 0
    for row in rows:
        if row.form == "10-K":
            ten_k += 1
        elif row.form == "10-Q":
            ten_q += 1
    return ten_k, ten_q


def needs_overflow(ten_k: int, ten_q: int) -> bool:
    return ten_k < OVERFLOW_TRIGGER or ten_q < OVERFLOW_TRIGGER


def has_enough(ten_k: int, ten_q: int) -> bool:
    return ten_k >= OVERFLOW_TARGET and ten_q >= OVERFLOW_TARGET


def sync_submissions(client: SecClient, session: Session, cik: int | str) -> SyncResult:
    """Refresh one company's SIC/fiscal year end and upsert its kept filings. Does not commit."""
    cik = pad_cik(cik)
    company = session.get(Company, cik)
    if company is None:
        raise LookupError(f"CIK {cik} is not in companies; run load_registry first")

    data = client.get_json(submissions_url(cik), "submissions")
    company.sic = _blank_to_none(data.get("sic"))
    company.sic_description = _blank_to_none(data.get("sicDescription"))
    company.fiscal_year_end = _blank_to_none(data.get("fiscalYearEnd"))

    filings = data.get("filings", {})
    rows = parse_filing_rows(filings.get("recent", {}))
    ten_k, ten_q = count_forms(rows)
    pages_fetched = 0

    if needs_overflow(ten_k, ten_q):
        for page in filings.get("files", []):
            page_rows = parse_filing_rows(client.get_json(SUBMISSIONS_BASE + page["name"], "submissions"))
            pages_fetched += 1
            rows.extend(page_rows)
            k, q = count_forms(page_rows)
            ten_k, ten_q = ten_k + k, ten_q + q
            if has_enough(ten_k, ten_q):
                break

    keep_forms = set(client.settings.sec.keep_forms)
    kept: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.form in keep_forms and row.accession not in kept:
            kept[row.accession] = {**asdict(row), "cik": cik}

    written = upsert_rows(
        session,
        SecFiling,
        list(kept.values()),
        conflict_cols=["accession"],
        update_cols=["cik", "form", "filing_date", "report_date", "primary_doc"],
    )
    session.flush()
    logger.info(
        "Submissions cik=%s: %d filings upserted (10-K=%d, 10-Q=%d, overflow pages=%d)",
        cik,
        written,
        ten_k,
        ten_q,
        pages_fetched,
    )
    return SyncResult(cik, written, ten_k, ten_q, pages_fetched)
