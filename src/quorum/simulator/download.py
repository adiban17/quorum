"""Download source filings for the simulator: pick filings, fetch their documents, write the catalog."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Company, SecFiling
from quorum.sec.client import SecClient, SecError, acc_dashed
from quorum.sec.filing_docs import FilingDocument, FilingIndexError, document_url, list_documents
from quorum.sec.registry import UniverseError

logger = logging.getLogger(__name__)

EIGHTK_SCAN_LIMIT = 10
PRESS_RELEASE_PREFIX = "EX-99.1"
SUPPORTED_EXTENSIONS = frozenset({".htm", ".html", ".txt", ".pdf"})
CATALOG_NAME = "catalog.jsonl"
NO_MAIN_DOCUMENT = "no main document"

_EXHIBIT_BASE = re.compile(r"^EX-\d+")
_UNSAFE_TYPE_CHARS = re.compile(r"[^A-Za-z0-9.-]")


class NoMainDocumentError(LookupError):
    """The filing has no downloadable document whose type equals its form."""

    def __init__(self) -> None:
        super().__init__(NO_MAIN_DOCUMENT)


@dataclass(frozen=True)
class ChosenFiling:
    cik: str
    ticker: str
    sector: str | None
    accession: str
    form: str
    filing_date: date
    report_date: date | None


@dataclass(frozen=True)
class CatalogEntry:
    """One catalog.jsonl line; the field order is the key order on disk."""

    cik: str
    ticker: str
    sector: str | None
    accession: str
    form: str
    report_date: str | None
    sequence: int | None
    doc_type: str
    raw_type: str
    filename: str
    path: str  # relative to settings.paths.raw_html_dir
    is_main: bool


CATALOG_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(CatalogEntry))


@dataclass(frozen=True)
class FilingDownload:
    entries: list[CatalogEntry]
    downloaded: int
    already_on_disk: int


@dataclass(frozen=True)
class Failure:
    ticker: str
    accession: str
    message: str


@dataclass
class DownloadResult:
    filings: int = 0
    documents: int = 0
    downloaded: int = 0
    already_on_disk: int = 0
    failures: list[Failure] = field(default_factory=list)


# --------------------------------------------------------------------------- pure helpers


def base_type(raw_type: str) -> str:
    """Exhibit base type: "EX-31.1" -> "EX-31", "EX-10.2" -> "EX-10". Other types come back upper-cased."""
    raw = raw_type.strip().upper()
    match = _EXHIBIT_BASE.match(raw)
    return match.group(0) if match else raw


def has_press_release(documents: Iterable[FilingDocument]) -> bool:
    return any(doc["type"].startswith(PRESS_RELEASE_PREFIX) for doc in documents)


def choose_documents(
    documents: Iterable[FilingDocument], form: str, exhibit_types: Iterable[str]
) -> list[tuple[FilingDocument, bool]]:
    """Keep the main document (type equals form) and exhibits whose base type is wanted, as (doc, is_main)."""
    wanted = {t.strip().upper() for t in exhibit_types}
    chosen: list[tuple[FilingDocument, bool]] = []
    for doc in documents:
        if doc["type"] == form:
            chosen.append((doc, True))
        elif base_type(doc["type"]) in wanted:
            chosen.append((doc, False))
    return chosen


def is_supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def document_filename(sequence: int | None, raw_type: str, filename: str) -> str:
    """Local name "<seq:03d>_<TYPE>_<filename>"; a missing sequence becomes 000."""
    safe_type = _UNSAFE_TYPE_CHARS.sub("_", raw_type.strip())
    return f"{sequence or 0:03d}_{safe_type}_{filename.strip()}"


def normalise_tickers(only: Iterable[str]) -> set[str]:
    return {t.strip().upper() for t in only}


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- selection


def _universe_companies(session: Session, settings: Settings, only: Sequence[str] | None) -> list[Company]:
    companies = list(
        session.scalars(select(Company).where(Company.in_universe.is_(True)).order_by(Company.ticker))
    )
    if only is None:
        return companies
    wanted = normalise_tickers(only)
    unknown = sorted(wanted - {c.ticker for c in companies})
    if unknown:
        raise UniverseError(f"Not in the universe ({settings.paths.companies_csv}): {', '.join(unknown)}")
    return [c for c in companies if c.ticker in wanted]


def _latest_periodic(session: Session, cik: str, form: str, limit: int) -> list[SecFiling]:
    if limit <= 0:
        return []
    stmt = (
        select(SecFiling)
        .where(SecFiling.cik == cik, SecFiling.form == form)
        .order_by(
            SecFiling.report_date.is_(None),  # NULL report dates last
            SecFiling.report_date.desc(),
            SecFiling.filing_date.desc(),
            SecFiling.accession.desc(),
        )
        .limit(limit)
    )
    return list(session.scalars(stmt))


def _pick_eightks(session: Session, client: SecClient, company: Company, wanted: int) -> list[SecFiling]:
    """Walk the newest EIGHTK_SCAN_LIMIT 8-Ks and keep the first `wanted` that carry an EX-99.1."""
    if wanted <= 0:
        return []
    stmt = (
        select(SecFiling)
        .where(SecFiling.cik == company.cik, SecFiling.form == "8-K")
        .order_by(SecFiling.filing_date.desc(), SecFiling.accession.desc())
        .limit(EIGHTK_SCAN_LIMIT)
    )
    picked: list[SecFiling] = []
    for filing in session.scalars(stmt):
        try:
            documents = list_documents(client, filing.cik, filing.accession)
        except (SecError, FilingIndexError) as exc:
            logger.warning(
                "%s: skipping 8-K %s, document index failed: %s", company.ticker, filing.accession, exc
            )
            continue
        if not has_press_release(documents):
            logger.info(
                "%s: 8-K %s has no %s, skipping", company.ticker, filing.accession, PRESS_RELEASE_PREFIX
            )
            continue
        picked.append(filing)
        if len(picked) >= wanted:
            break
    return picked


def select_filings(
    session: Session, settings: Settings, client: SecClient, only: Sequence[str] | None = None
) -> list[ChosenFiling]:
    """Choose the dataset's filings for universe companies (or just `only`), ordered by ticker then form.

    Raises UniverseError before any SEC request if a ticker in `only` is not in the universe.
    """
    companies = _universe_companies(session, settings, only)
    dataset = settings.dataset
    chosen: list[ChosenFiling] = []
    for company in companies:
        tenks = _latest_periodic(session, company.cik, "10-K", dataset.tenk_per_company)
        tenqs = _latest_periodic(session, company.cik, "10-Q", dataset.tenq_per_company)
        eightks = _pick_eightks(session, client, company, dataset.eightk_per_company)
        for label, got, wanted in (
            ("10-K", tenks, dataset.tenk_per_company),
            ("10-Q", tenqs, dataset.tenq_per_company),
            (f"8-K with {PRESS_RELEASE_PREFIX}", eightks, dataset.eightk_per_company),
        ):
            if len(got) < wanted:
                logger.warning("%s: only %d of %d %s filings found", company.ticker, len(got), wanted, label)
        chosen.extend(
            ChosenFiling(
                cik=company.cik,
                ticker=company.ticker,
                sector=company.sector,
                accession=f.accession,
                form=f.form,
                filing_date=f.filing_date,
                report_date=f.report_date,
            )
            for f in (*tenks, *tenqs, *eightks)
        )
    logger.info("Selected %d filings for %d companies", len(chosen), len(companies))
    return chosen


# --------------------------------------------------------------------------- download


def download_filing(client: SecClient, filing: ChosenFiling, settings: Settings) -> FilingDownload:
    """Download the main document and wanted exhibits of one filing into raw_html_dir/<accession>/.

    Files already on disk (non-empty) are not fetched again. Raises NoMainDocumentError, before any
    download, when no supported document has a type equal to the form.
    """
    accession = acc_dashed(filing.accession)
    documents = list_documents(client, filing.cik, accession)

    chosen: list[tuple[FilingDocument, bool]] = []
    for doc, is_main in choose_documents(documents, filing.form, settings.dataset.exhibit_types):
        if is_supported(doc["filename"]):
            chosen.append((doc, is_main))
        else:
            logger.info(
                "%s %s: skipping %s %s (unsupported file type)",
                filing.ticker,
                accession,
                doc["type"],
                doc["filename"],
            )
    if not any(is_main for _, is_main in chosen):
        raise NoMainDocumentError()

    raw_dir = settings.paths.raw_html_dir
    entries: list[CatalogEntry] = []
    downloaded = on_disk = 0
    for doc, is_main in chosen:
        url = document_url(filing.cik, accession, doc["filename"])  # also rejects unsafe names
        relative = f"{accession}/{document_filename(doc['sequence'], doc['type'], doc['filename'])}"
        target = raw_dir / relative
        if target.is_file() and target.stat().st_size > 0:
            on_disk += 1
        else:
            _write_atomic(target, client.get_bytes(url, "archive"))
            downloaded += 1
        entries.append(
            CatalogEntry(
                cik=filing.cik,
                ticker=filing.ticker,
                sector=filing.sector,
                accession=accession,
                form=filing.form,
                report_date=filing.report_date.isoformat() if filing.report_date else None,
                sequence=doc["sequence"],
                doc_type=filing.form if is_main else base_type(doc["type"]),
                raw_type=doc["type"],
                filename=doc["filename"],
                path=relative,
                is_main=is_main,
            )
        )
    logger.info(
        "%s %s %s: %d documents (%d downloaded, %d already on disk)",
        filing.ticker,
        filing.form,
        accession,
        len(entries),
        downloaded,
        on_disk,
    )
    return FilingDownload(entries, downloaded, on_disk)


# --------------------------------------------------------------------------- catalog


def catalog_path(settings: Settings) -> Path:
    return settings.paths.raw_html_dir / CATALOG_NAME


def _catalog_sort_key(row: dict[str, Any]) -> tuple[str, str, int]:
    sequence = row["sequence"]
    return (row["ticker"], row["accession"], sequence if sequence is not None else -1)


def read_catalog(path: Path) -> list[dict[str, Any]]:
    """Read catalog.jsonl (missing file = empty). Raises ValueError on a line that is not a catalog entry."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"{path} line {line_no}: not valid JSON") from exc
        if not isinstance(row, dict) or not set(CATALOG_FIELDS) <= row.keys():
            raise ValueError(f"{path} line {line_no}: not a catalog entry")
        rows.append({name: row[name] for name in CATALOG_FIELDS})
    return rows


def write_catalog(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows sorted by (ticker, accession, sequence), one JSON object per line, atomically."""
    ordered = sorted(rows, key=_catalog_sort_key)
    _write_atomic(path, "".join(json.dumps(row) + "\n" for row in ordered).encode("utf-8"))
    return len(ordered)


# --------------------------------------------------------------------------- run


def run_download(
    session: Session, client: SecClient, settings: Settings, only: Sequence[str] | None = None
) -> DownloadResult:
    """Select, download and catalogue filings. One failed filing never stops the run.

    Without `only` the catalog is rewritten from this run. With `only` it is merged: those tickers' lines
    are replaced and every other ticker's lines are kept.
    """
    path = catalog_path(settings)
    kept: list[dict[str, Any]] = []
    if only is not None:
        replaced = normalise_tickers(only)
        kept = [row for row in read_catalog(path) if row["ticker"] not in replaced]

    filings = select_filings(session, settings, client, only)
    result = DownloadResult(filings=len(filings))
    entries: list[CatalogEntry] = []
    for filing in filings:
        try:
            got = download_filing(client, filing, settings)
        except NoMainDocumentError:
            logger.warning(
                "%s %s %s: %s, skipping filing",
                filing.ticker,
                filing.form,
                filing.accession,
                NO_MAIN_DOCUMENT,
            )
            result.failures.append(Failure(filing.ticker, filing.accession, NO_MAIN_DOCUMENT))
            continue
        except Exception as exc:  # one filing must never stop the run
            logger.exception("%s %s %s: download failed", filing.ticker, filing.form, filing.accession)
            result.failures.append(Failure(filing.ticker, filing.accession, f"{type(exc).__name__}: {exc}"))
            continue
        entries.extend(got.entries)
        result.downloaded += got.downloaded
        result.already_on_disk += got.already_on_disk

    result.documents = len(entries)
    total = write_catalog(path, [*kept, *(asdict(e) for e in entries)])
    logger.info(
        "Download finished: %d filings, %d documents (%d downloaded, %d on disk), %d failures; "
        "catalog has %d lines",
        result.filings,
        result.documents,
        result.downloaded,
        result.already_on_disk,
        len(result.failures),
        total,
    )
    return result
