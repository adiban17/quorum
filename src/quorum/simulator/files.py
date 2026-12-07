"""File helpers shared by the simulator steps: atomic writes and JSON Lines tables."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

Row = dict[str, Any]


class DatasetError(RuntimeError):
    """A dataset input file is missing or unusable (an earlier build step has not run)."""


def write_atomic(path: Path, data: bytes) -> None:
    """Write data to path via a temp file in the same directory and os.replace, so readers never see half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def read_jsonl(path: Path, fields: Sequence[str]) -> list[Row]:
    """Read a JSON Lines table (missing file = empty), each row rebuilt with exactly `fields` in order.

    Raises ValueError naming the file and line for invalid JSON or a row missing any field.
    """
    if not path.exists():
        return []
    rows: list[Row] = []
    for line_no, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"{path} line {line_no}: not valid JSON") from exc
        if not isinstance(row, dict) or not set(fields) <= row.keys():
            raise ValueError(f"{path} line {line_no}: missing fields, expected {list(fields)}")
        rows.append({name: row[name] for name in fields})
    return rows


def require_jsonl(path: Path, fields: Sequence[str], step: str) -> list[Row]:
    """Like read_jsonl, but a missing file raises DatasetError naming the build step that writes it."""
    if not path.exists():
        raise DatasetError(f"{path} not found; run: python -m quorum.cli build-dataset --step {step}")
    return read_jsonl(path, fields)


def write_jsonl(path: Path, rows: Iterable[Row], sort_key: Callable[[Row], Any] | None = None) -> int:
    """Write rows (sorted by sort_key if given), one JSON object per line, atomically. Returns the count."""
    ordered = sorted(rows, key=sort_key) if sort_key is not None else list(rows)
    write_atomic(path, "".join(json.dumps(row) + "\n" for row in ordered).encode("utf-8"))
    return len(ordered)


def append_jsonl(path: Path, row: Row) -> None:
    """Append one line and flush it to disk, so a crash keeps every line already written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def normalise_tickers(only: Iterable[str]) -> set[str]:
    return {t.strip().upper() for t in only}


def merge_for_only(existing: Iterable[Row], new: Iterable[Row], only: Iterable[str]) -> list[Row]:
    """Keep existing rows whose ticker is not in `only`, then add the new rows."""
    replaced = normalise_tickers(only)
    return [*(row for row in existing if row["ticker"] not in replaced), *new]


def doc_sort_key(row: Row) -> tuple[str, str, int]:
    """(ticker, accession, sequence) with a missing sequence first: the catalog and rendered order."""
    sequence = row["sequence"]
    return (row["ticker"], row["accession"], sequence if sequence is not None else -1)
