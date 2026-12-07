"""The 10-K main documents of one split, cut from the packet manifest (ground truth: eval code only)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quorum.config import Settings
from quorum.fileio import write_atomic
from quorum.simulator.files import Row
from quorum.simulator.packets import KIND_FULL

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


def write_report(path: Path, data: dict[str, Any]) -> None:
    write_atomic(path, (json.dumps(data, indent=2, default=str) + "\n").encode("utf-8"))
