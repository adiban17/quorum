"""The 10-K main documents of one split, cut from the packet manifest (ground truth: eval code only)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from quorum.config import Settings
from quorum.eval.dataset_stats import load_manifest
from quorum.fileio import write_atomic
from quorum.simulator.files import Row, read_jsonl
from quorum.simulator.packets import KIND_FULL
from quorum.simulator.render import RENDER_FIELDS, RENDER_OPTIONAL, STATUS_OK, rendered_path

TENK = "10-K"


@dataclass(frozen=True)
class TenkDoc:
    packet_id: str
    file: str  # packet PDF, relative to packets_dir
    split: str
    ticker: str
    cik: str
    accession: str
    start_page: int  # 1-based in the packet, inclusive
    end_page: int
    report_date: str | None

    @property
    def page_count(self) -> int:
        return self.end_page - self.start_page + 1

    def to_document(self, page_no: int) -> int:
        """A packet page number as a 1-based page of the 10-K document."""
        return page_no - self.start_page + 1


def tenk_documents(entries: Iterable[Row], split: str) -> list[TenkDoc]:
    """Every 10-K main document in the split's FULL packets, each accession once (its first packet by
    packet_id), in packet order."""
    seen: set[str] = set()
    docs: list[TenkDoc] = []
    for entry in sorted(entries, key=lambda e: e["packet_id"]):
        if entry["kind"] != KIND_FULL or entry["split"] != split:
            continue
        for doc in sorted(entry["docs"], key=lambda d: d["start_page"]):
            if doc["doc_type"] != TENK or doc["form"] != TENK or doc["accession"] in seen:
                continue
            seen.add(doc["accession"])
            docs.append(
                TenkDoc(
                    packet_id=entry["packet_id"],
                    file=entry["file"],
                    split=entry["split"],
                    ticker=doc["ticker"],
                    cik=doc["cik"],
                    accession=doc["accession"],
                    start_page=int(doc["start_page"]),
                    end_page=int(doc["end_page"]),
                    report_date=doc.get("report_date"),
                )
            )
    return docs


def reports_dir(settings: Settings) -> Path:
    return settings.project_root / "reports"


def labels_path(settings: Settings) -> Path:
    return settings.paths.data_dir / "labels" / "statement_pages.csv"


def template_path(settings: Settings) -> Path:
    return settings.paths.data_dir / "labels" / "statement_pages_template.csv"


@dataclass(frozen=True)
class RenderedMain:
    sequence: int
    path: Path
    page_count: int | None


def rendered_main_pdfs(settings: Settings) -> dict[str, list[RenderedMain]]:
    """Accession -> its rendered main-document PDFs (status ok), by sequence. A filing can have two (ADBE files its
    10-K both as HTML and as a PDF copy)."""
    rows: list[Row] = read_jsonl(rendered_path(settings), RENDER_FIELDS, RENDER_OPTIONAL)
    out: dict[str, list[RenderedMain]] = {}
    for row in rows:
        if row["is_main"] and row["status"] == STATUS_OK and row["pdf_path"]:
            sequence = row["sequence"] if isinstance(row["sequence"], int) else 0
            page_count = row["page_count"] if isinstance(row["page_count"], int) else None
            out.setdefault(row["accession"], []).append(
                RenderedMain(sequence, settings.paths.pdf_dir / row["pdf_path"], page_count)
            )
    for mains in out.values():
        mains.sort(key=lambda m: m.sequence)
    return out


def rendered_pdf_for(doc: TenkDoc, rendered: dict[str, list[RenderedMain]]) -> Path | None:
    """The rendered PDF the document was cut from: the main row whose page count equals the manifest range, else
    the lowest sequence; None when the accession has no ok main row."""
    mains = rendered.get(doc.accession, [])
    same_size = [m for m in mains if m.page_count == doc.page_count]
    chosen = same_size[0] if same_size else (mains[0] if mains else None)
    return chosen.path if chosen is not None else None


def pdf_page_count(path: Path) -> int | None:
    """The PDF's page count, or None when it is missing or cannot be opened."""
    if not path.is_file():
        return None
    try:
        with pymupdf.open(path) as pdf:
            return pdf.page_count
    except (RuntimeError, ValueError):
        return None


@dataclass(frozen=True)
class TenkListing:
    doc: TenkDoc
    pdf_path: Path | None  # the rendered 10-K PDF (absolute); None when rendered.jsonl has no ok main row
    pdf_pages: int | None  # None when the PDF is missing or unreadable


def list_tenks(settings: Settings, split: str) -> list[TenkListing]:
    """The split's 10-Ks (each accession once) with their rendered PDF and its page count. Read-only. Raises
    DatasetError without a manifest."""
    rendered = rendered_main_pdfs(settings)
    listings = []
    for doc in tenk_documents(load_manifest(settings), split):
        path = rendered_pdf_for(doc, rendered)
        resolved = path.resolve() if path is not None else None
        listings.append(TenkListing(doc, resolved, pdf_page_count(resolved) if resolved is not None else None))
    return listings


def write_report(path: Path, data: dict[str, Any]) -> None:
    write_atomic(path, (json.dumps(data, indent=2, default=str) + "\n").encode("utf-8"))
