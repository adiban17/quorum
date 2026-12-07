"""Repository functions for reading and writing pipeline records."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, TypeVar

from sqlalchemy import insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from quorum.db.models import Base

# 500 rows keeps every multi-row statement well under SQLite's bound-variable limit.
UPSERT_CHUNK_SIZE = 500

T = TypeVar("T")


def chunked(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Yield consecutive slices of at most size items."""
    if size <= 0:
        raise ValueError(f"chunk size must be positive, got {size}")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def upsert_rows(
    session: Session,
    model: type[Base],
    rows: Sequence[Mapping[str, Any]],
    conflict_cols: Sequence[str],
    update_cols: Sequence[str],
    chunk_size: int = UPSERT_CHUNK_SIZE,
) -> int:
    """INSERT ... ON CONFLICT DO UPDATE rows into model's table, chunk_size rows per statement.

    Every row must have the same keys. Does not commit. Returns the number of rows sent.
    """
    for chunk in chunked(rows, chunk_size):
        stmt = sqlite_insert(model).values(list(chunk))
        stmt = stmt.on_conflict_do_update(
            index_elements=list(conflict_cols),
            set_={col: stmt.excluded[col] for col in update_cols},
        )
        session.execute(stmt)
    return len(rows)


def insert_rows(
    session: Session,
    model: type[Base],
    rows: Sequence[Mapping[str, Any]],
    chunk_size: int = UPSERT_CHUNK_SIZE,
) -> int:
    """Plain INSERT of rows into model's table, chunk_size rows per statement.

    Every row must have the same keys. Does not commit. Returns the number of rows sent.
    """
    for chunk in chunked(rows, chunk_size):
        session.execute(insert(model).values(list(chunk)))
    return len(rows)
