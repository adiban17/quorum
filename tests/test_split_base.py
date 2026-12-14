"""Tests for quorum.split.base: start normalisation, ranges and document writing."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from conftest import make_pdf
from quorum.split.base import normalise_starts, starts_to_ranges, write_documents


def test_normalise_starts() -> None:
    assert normalise_starts([5, 2, 2, 9, -1, 12], 10) == [0, 2, 5, 9]
    assert normalise_starts([], 3) == [0]
    assert normalise_starts([0], 0) == []


def test_starts_to_ranges() -> None:
    assert starts_to_ranges([0, 3, 4], 7) == [(0, 2), (3, 3), (4, 6)]
    assert starts_to_ranges([4, 0], 5) == [(0, 3), (4, 4)]
    assert starts_to_ranges([], 2) == [(0, 1)]
    assert starts_to_ranges([0], 0) == []


def test_write_documents_page_counts_add_up(tmp_path: Path) -> None:
    packet = make_pdf(tmp_path / "packet.pdf", 7, label="pg")
    ranges = starts_to_ranges([0, 3, 4], 7)

    paths = write_documents(packet, ranges, tmp_path / "out")

    assert [p.name for p in paths] == ["1.pdf", "2.pdf", "3.pdf"]
    counts = []
    for path, (start, _end) in zip(paths, ranges, strict=True):
        with pymupdf.open(path) as doc:
            counts.append(doc.page_count)
            assert doc[0].get_text().strip() == f"pg {start + 1}"
    assert counts == [3, 1, 3]
    assert sum(counts) == 7
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_write_documents_rejects_out_of_range(tmp_path: Path) -> None:
    packet = make_pdf(tmp_path / "packet.pdf", 2)
    with pytest.raises(ValueError, match="outside"):
        write_documents(packet, [(0, 2)], tmp_path / "out")
