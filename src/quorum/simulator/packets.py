"""Assemble multi-document filing packets with page-level ground truth.

Writes, under settings.paths.packets_dir:
- pdf/pkt_0001.pdf ...       the packets
- manifest.jsonl             ground truth (docs and page ranges); only quorum.eval may read it
- packets.jsonl              the same without docs, for the mailer
- splits.jsonl               the company-level train/test split
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pymupdf

from quorum.config import Settings
from quorum.fileio import write_atomic
from quorum.simulator.files import DatasetError, Row, doc_sort_key, require_jsonl, write_jsonl
from quorum.simulator.render import RENDER_FIELDS, RENDER_OPTIONAL, RENDER_VERSION, STATUS_OK, rendered_path

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.jsonl"
PACKETS_NAME = "packets.jsonl"
SPLITS_NAME = "splits.jsonl"
PDF_SUBDIR = "pdf"

KIND_FULL, KIND_BUNDLE, KIND_SINGLE = "full", "bundle", "single"
SPLIT_TRAIN, SPLIT_TEST = "train", "test"
UNKNOWN_SECTOR = "Unknown"
FULL_FORMS = ("10-K", "10-Q")
BUNDLE_SIZES = (2, 3)

PACKET_FIELDS: tuple[str, ...] = (
    "packet_id",
    "file",
    "attachment_name",
    "sha256",
    "kind",
    "split",
    "page_count",
    "size_mb",
    "render_version",  # RENDER_VERSION of every document in the packet
)
PACKET_OPTIONAL: dict[str, Any] = {"render_version": None}  # packets built before render version 2 lack it
MANIFEST_FIELDS: tuple[str, ...] = (*PACKET_FIELDS, "docs")
DOC_FIELDS: tuple[str, ...] = (
    "start_page",
    "end_page",
    "doc_type",
    "raw_type",
    "cik",
    "ticker",
    "accession",
    "form",
    "report_date",
)
SPLIT_FIELDS: tuple[str, ...] = ("cik", "ticker", "sector", "split")

_NAME_START = date(2024, 1, 1)
_NAME_DAYS = (date(2025, 12, 31) - _NAME_START).days + 1


@dataclass(frozen=True)
class CompanySplit:
    cik: str
    ticker: str
    sector: str
    split: str


@dataclass(frozen=True)
class PacketPlan:
    kind: str
    split: str
    docs: tuple[Row, ...]  # rendered.jsonl rows, in packet order


@dataclass
class PacketsResult:
    full: int = 0
    bundle: int = 0
    single: int = 0
    dropped: int = 0
    pages: int = 0
    companies: dict[str, int] = field(default_factory=dict)  # split -> company count
    errors: list[str] = field(default_factory=list)


def manifest_path(settings: Settings) -> Path:
    return settings.paths.packets_dir / MANIFEST_NAME


def packets_index_path(settings: Settings) -> Path:
    return settings.paths.packets_dir / PACKETS_NAME


def splits_path(settings: Settings) -> Path:
    return settings.paths.packets_dir / SPLITS_NAME


# --------------------------------------------------------------------------- split


def split_companies(rows: Iterable[Row], settings: Settings) -> dict[str, CompanySplit]:
    """Company-level split: per sector (sorted), shuffle the sorted tickers with Random(seed) and put the
    first dataset.test_companies_per_sector in test, the rest in train."""
    companies: dict[str, tuple[str, str]] = {}
    for row in rows:
        companies.setdefault(row["ticker"], (row["cik"], row["sector"] or UNKNOWN_SECTOR))
    by_sector: dict[str, list[str]] = defaultdict(list)
    for ticker, (_cik, sector) in companies.items():
        by_sector[sector].append(ticker)

    n_test = settings.dataset.test_companies_per_sector
    rng = random.Random(settings.dataset.seed)
    result: dict[str, CompanySplit] = {}
    for sector in sorted(by_sector):
        tickers = sorted(by_sector[sector])
        rng.shuffle(tickers)
        if len(tickers) <= n_test:
            logger.warning("Sector %s has %d companies; none left for train", sector, len(tickers))
        for position, ticker in enumerate(tickers):
            split = SPLIT_TEST if position < n_test else SPLIT_TRAIN
            result[ticker] = CompanySplit(companies[ticker][0], ticker, sector, split)
    return dict(sorted(result.items()))


# --------------------------------------------------------------------------- planning


def is_single_candidate(row: Row) -> bool:
    return (
        (row["is_main"] and row["form"] == "8-K")
        or row["raw_type"].startswith("EX-99.1")
        or row["doc_type"] == "EX-21"
    )


def is_bundle_candidate(row: Row) -> bool:
    return (row["is_main"] and row["form"] == "10-Q") or is_single_candidate(row)


def _full_plans(rows: Sequence[Row], splits: dict[str, CompanySplit]) -> list[PacketPlan]:
    filings: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in rows:
        if row["form"] in FULL_FORMS:
            filings[(row["ticker"], row["accession"])].append(row)
    plans = []
    for (ticker, accession), docs in sorted(filings.items()):
        mains = [d for d in docs if d["is_main"]]
        if not mains:
            logger.warning("%s %s: main document not rendered ok; no full packet", ticker, accession)
            continue
        exhibits = sorted((d for d in docs if not d["is_main"]), key=doc_sort_key)
        plans.append(PacketPlan(KIND_FULL, splits[ticker].split, (*mains, *exhibits)))
    return plans


def _pick_split(rng: random.Random, sizes: dict[str, int]) -> str:
    names = sorted(sizes)
    return rng.choices(names, weights=[sizes[n] for n in names])[0]


def plan_packets(
    rows: Sequence[Row], splits: dict[str, CompanySplit], settings: Settings, rng: random.Random
) -> list[PacketPlan]:
    """Plan FULL, then BUNDLE, then SINGLE packets from status-ok rows. A doc is used at most once across
    BUNDLE and SINGLE packets."""
    rows = sorted(rows, key=doc_sort_key)
    plans = _full_plans(rows, splits)

    # remaining[split][ticker] -> unused bundle candidates (a superset of the single candidates)
    remaining: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if is_bundle_candidate(row):
            remaining[splits[row["ticker"]].split][row["ticker"]].append(row)

    def take(split: str, row: Row) -> None:
        docs = remaining[split][row["ticker"]]
        docs.remove(row)
        if not docs:
            del remaining[split][row["ticker"]]

    wanted = settings.dataset.bundle_packets
    for made in range(wanted):
        eligible = {
            split: sum(len(d) for d in by_ticker.values())
            for split, by_ticker in remaining.items()
            if len(by_ticker) >= min(BUNDLE_SIZES)
        }
        if not eligible:
            logger.warning("Ran out of bundle documents: made %d of %d bundle packets", made, wanted)
            break
        split = _pick_split(rng, eligible)
        tickers = sorted(remaining[split])
        k = min(rng.choice(BUNDLE_SIZES), len(tickers))
        docs = []
        for ticker in rng.sample(tickers, k):
            row = rng.choice(remaining[split][ticker])
            take(split, row)
            docs.append(row)
        rng.shuffle(docs)
        plans.append(PacketPlan(KIND_BUNDLE, split, tuple(docs)))

    wanted = settings.dataset.single_packets
    for made in range(wanted):
        pools = {
            split: [r for docs in by_ticker.values() for r in docs if is_single_candidate(r)]
            for split, by_ticker in sorted(remaining.items())
        }
        pools = {split: pool for split, pool in pools.items() if pool}
        if not pools:
            logger.warning("Ran out of single documents: made %d of %d single packets", made, wanted)
            break
        split = _pick_split(rng, {s: len(p) for s, p in pools.items()})
        row = rng.choice(sorted(pools[split], key=doc_sort_key))
        take(split, row)
        plans.append(PacketPlan(KIND_SINGLE, split, (row,)))
    return plans


# --------------------------------------------------------------------------- PDFs


def attachment_name(rng: random.Random) -> str:
    """A neutral file name that never carries a ticker, company or form."""
    template = rng.randrange(4)
    if template == 0:
        day = _NAME_START + timedelta(days=rng.randrange(_NAME_DAYS))
        return f"docs_{day:%Y_%m_%d}.pdf"
    if template == 1:
        return f"scan{rng.randrange(10_000):04d}.pdf"
    if template == 2:
        return f"Q{rng.randint(1, 4)} pack.pdf"
    return f"filings_batch_{rng.randint(1, 999)}.pdf"


def merge_pdfs(paths: Sequence[Path]) -> tuple[bytes, list[tuple[int, int]]]:
    """Concatenate PDFs; return the bytes and each source's 1-based page range.

    Saved with garbage=3, deflate=True and no_new_id=True: without a random trailer /ID the same inputs
    always give the same bytes (and sha256), so a rebuild does not make sent packets look new.
    """
    out = pymupdf.open()
    ranges: list[tuple[int, int]] = []
    try:
        for path in paths:
            with pymupdf.open(path) as src:
                start = out.page_count + 1
                out.insert_pdf(src)
                ranges.append((start, out.page_count))
        return out.tobytes(garbage=3, deflate=True, no_new_id=True), ranges
    finally:
        out.close()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _doc_entry(row: Row, start: int, end: int) -> Row:
    return {
        "start_page": start,
        "end_page": end,
        "doc_type": row["doc_type"],
        "raw_type": row["raw_type"],
        "cik": row["cik"],
        "ticker": row["ticker"],
        "accession": row["accession"],
        "form": row["form"],
        "report_date": row["report_date"],
    }


# --------------------------------------------------------------------------- validation


def validate_manifest(entries: Iterable[Row], packets_dir: Path) -> list[str]:
    """Return every problem found (empty list = valid): page ranges contiguous from 1, non-overlapping and
    ending at page_count; file present with matching page count and sha256; no company in two splits."""
    errors: list[str] = []
    company_splits: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        pid = entry["packet_id"]
        docs = sorted(entry["docs"], key=lambda d: d["start_page"])
        if not docs:
            errors.append(f"{pid}: no documents")
        expected = 1
        for doc in docs:
            start, end = doc["start_page"], doc["end_page"]
            label = f"{doc['ticker']} {doc['raw_type']}"
            if start > expected:
                errors.append(f"{pid}: gap, pages {expected}-{start - 1} belong to no document")
            elif start < expected:
                errors.append(f"{pid}: {label} starts at page {start}, overlapping page {expected - 1}")
            if end < start:
                errors.append(f"{pid}: {label} ends (page {end}) before it starts (page {start})")
            expected = max(expected, end + 1)
            company_splits[doc["ticker"]].add(entry["split"])
        if entry.get("render_version") != RENDER_VERSION:
            errors.append(
                f"{pid}: built from render version {entry.get('render_version')}, not {RENDER_VERSION}; "
                "rebuild with: python -m quorum.cli build-dataset"
            )
        if docs and expected - 1 != entry["page_count"]:
            errors.append(
                f"{pid}: documents end at page {expected - 1} but page_count is {entry['page_count']}"
            )

        path = packets_dir / entry["file"]
        if not path.is_file():
            errors.append(f"{pid}: file {entry['file']} is missing")
            continue
        data = path.read_bytes()
        if _sha256(data) != entry["sha256"]:
            errors.append(f"{pid}: sha256 of {entry['file']} does not match")
        try:
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                actual = doc.page_count
        except RuntimeError as exc:  # pymupdf.FileDataError
            errors.append(f"{pid}: {entry['file']} is not a readable PDF ({exc})")
            continue
        if actual != entry["page_count"]:
            errors.append(f"{pid}: file has {actual} pages but page_count is {entry['page_count']}")

    for ticker, seen in sorted(company_splits.items()):
        if len(seen) > 1:
            errors.append(f"company {ticker} appears in more than one split: {', '.join(sorted(seen))}")
    return errors


# --------------------------------------------------------------------------- build


def build_packets(settings: Settings) -> PacketsResult:
    """Rebuild every packet, the manifests and the split from rendered.jsonl. Deterministic for a seed.

    Every packet PDF is regenerated (old ones are deleted first); nothing from an earlier build is kept.
    Raises DatasetError if any usable rendered row predates RENDER_VERSION (its PDF may carry the EDGAR
    wrapper line, a label leak)."""
    rows = require_jsonl(rendered_path(settings), RENDER_FIELDS, "render", RENDER_OPTIONAL)
    splits = split_companies(rows, settings)
    ok_rows = [r for r in rows if r["status"] == STATUS_OK]
    stale = [r for r in ok_rows if r["render_version"] != RENDER_VERSION]
    if stale:
        raise DatasetError(
            f"{len(stale)} rendered documents predate render version {RENDER_VERSION} (EDGAR wrapper not "
            "stripped); run: python -m quorum.cli build-dataset --step render"
        )
    rng = random.Random(settings.dataset.seed)
    plans = plan_packets(ok_rows, splits, settings, rng)

    packets_dir = settings.paths.packets_dir
    pdf_dir = packets_dir / PDF_SUBDIR
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for old in pdf_dir.glob("pkt_*.pdf"):
        old.unlink()

    result = PacketsResult()
    max_mb = settings.dataset.max_packet_mb
    entries: list[Row] = []
    for plan in plans:
        name = attachment_name(rng)
        data, ranges = merge_pdfs([settings.paths.pdf_dir / row["pdf_path"] for row in plan.docs])
        size_mb = round(len(data) / 2**20, 2)
        if len(data) / 2**20 > max_mb:
            logger.warning(
                "Dropping %s packet of %d documents (%s): %.2f MB is over %s MB",
                plan.kind,
                len(plan.docs),
                ", ".join(f"{r['ticker']} {r['raw_type']}" for r in plan.docs),
                len(data) / 2**20,
                max_mb,
            )
            result.dropped += 1
            continue
        packet_id = f"pkt_{len(entries) + 1:04d}"
        relative = f"{PDF_SUBDIR}/{packet_id}.pdf"
        write_atomic(packets_dir / relative, data)
        page_count = ranges[-1][1]
        entries.append(
            {
                "packet_id": packet_id,
                "file": relative,
                "attachment_name": name,
                "sha256": _sha256(data),
                "kind": plan.kind,
                "split": plan.split,
                "page_count": page_count,
                "size_mb": size_mb,
                "render_version": RENDER_VERSION,
                "docs": [_doc_entry(row, s, e) for row, (s, e) in zip(plan.docs, ranges, strict=True)],
            }
        )
        setattr(result, plan.kind, getattr(result, plan.kind) + 1)
        result.pages += page_count
        logger.info(
            "%s: %s %s, %d documents, %d pages", packet_id, plan.kind, plan.split, len(plan.docs), page_count
        )

    result.errors = validate_manifest(entries, packets_dir)
    for error in result.errors:
        logger.warning("Manifest check: %s", error)
    write_jsonl(splits_path(settings), (asdict(s) for s in splits.values()))
    write_jsonl(manifest_path(settings), entries)
    write_jsonl(packets_index_path(settings), ({k: e[k] for k in PACKET_FIELDS} for e in entries))
    for split in (SPLIT_TRAIN, SPLIT_TEST):
        result.companies[split] = sum(1 for s in splits.values() if s.split == split)
    logger.info(
        "Packets finished: %d full, %d bundle, %d single, %d dropped, %d pages, %d manifest errors",
        result.full,
        result.bundle,
        result.single,
        result.dropped,
        result.pages,
        len(result.errors),
    )
    return result
