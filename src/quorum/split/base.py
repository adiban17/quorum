"""Splitter interface shared by all splitting strategies, plus page-range and document-writing helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

import pymupdf

from quorum.fileio import write_atomic
from quorum.pdfutils.pages import PageFeatures

Range = tuple[int, int]  # 0-based, inclusive


class Splitter(Protocol):
    """Predicts which pages start a new document.

    method names what actually ran (stored as documents.split_method); a splitter that falls back to the
    rules reports "rules".
    """

    method: str

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        """0-based start pages: sorted, unique, always including 0 (empty for an empty packet)."""
        ...


def normalise_starts(starts: Iterable[int], page_count: int) -> list[int]:
    """Sorted, unique starts inside [0, page_count), always including 0 when there is a page."""
    if page_count <= 0:
        return []
    return sorted({0, *(int(s) for s in starts if 0 <= int(s) < page_count)})


def starts_to_ranges(starts: Sequence[int], page_count: int) -> list[Range]:
    """0-based inclusive (start, end) ranges covering every page, one per start."""
    ordered = normalise_starts(starts, page_count)
    if not ordered:
        return []
    ends = [s - 1 for s in ordered[1:]] + [page_count - 1]
    return list(zip(ordered, ends, strict=True))


def write_documents(packet_pdf: Path, ranges: Sequence[Range], out_dir: Path) -> list[Path]:
    """Write each range of packet_pdf to out_dir/<n>.pdf (n 1-based), atomically. Returns the paths."""
    paths: list[Path] = []
    with pymupdf.open(packet_pdf) as src:
        for number, (start, end) in enumerate(ranges, start=1):
            if not 0 <= start <= end < src.page_count:
                raise ValueError(f"range {start}-{end} is outside the packet's {src.page_count} pages")
            out = pymupdf.open()
            try:
                out.insert_pdf(src, from_page=start, to_page=end)
                data = out.tobytes(garbage=3, deflate=True, no_new_id=True)
            finally:
                out.close()
            path = out_dir / f"{number}.pdf"
            write_atomic(path, data)
            paths.append(path)
    return paths
