"""Tests for quorum.db.repo: chunking and chunked SQLite upserts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import Engine, event, func, select
from sqlalchemy.orm import Session

from quorum.db.models import Company
from quorum.db.repo import UPSERT_CHUNK_SIZE, chunked, insert_rows, upsert_rows


def test_chunked_splits_into_slices() -> None:
    assert [list(c) for c in chunked(list(range(7)), 3)] == [[0, 1, 2], [3, 4, 5], [6]]
    assert list(chunked([], 3)) == []


@pytest.mark.parametrize("size", [0, -1])
def test_chunked_rejects_non_positive_size(size: int) -> None:
    with pytest.raises(ValueError):
        list(chunked([1], size))


def _companies(n: int, name: str = "Co") -> list[dict[str, Any]]:
    now = datetime.now(UTC)
    return [
        {"cik": f"{i:010d}", "ticker": f"T{i}", "name": f"{name} {i}", "updated_at": now}
        for i in range(1, n + 1)
    ]


def _count_inserts(engine: Engine) -> list[str]:
    statements: list[str] = []

    def before(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        if statement.lstrip().upper().startswith("INSERT"):
            statements.append(statement)

    event.listen(engine, "before_cursor_execute", before)
    return statements


def test_upsert_1200_rows_in_chunks_of_500(db_session: Session, db_engine: Engine) -> None:
    inserts = _count_inserts(db_engine)

    written = upsert_rows(db_session, Company, _companies(1200), ["cik"], ["ticker", "name", "updated_at"])

    assert UPSERT_CHUNK_SIZE == 500
    assert written == 1200
    assert len(inserts) == 3  # 500 + 500 + 200
    assert db_session.scalar(select(func.count()).select_from(Company)) == 1200


def test_upsert_updates_existing_rows(db_session: Session) -> None:
    upsert_rows(db_session, Company, _companies(1200), ["cik"], ["name"])
    upsert_rows(db_session, Company, _companies(1200, name="Renamed"), ["cik"], ["name"])
    db_session.expire_all()

    assert db_session.scalar(select(func.count()).select_from(Company)) == 1200
    assert db_session.get(Company, "0000000777").name == "Renamed 777"


def test_upsert_leaves_columns_not_listed(db_session: Session) -> None:
    upsert_rows(db_session, Company, _companies(1), ["cik"], ["name"])
    company = db_session.get(Company, "0000000001")
    company.sector = "Technology"
    db_session.flush()

    upsert_rows(db_session, Company, _companies(1, name="New"), ["cik"], ["name"])
    db_session.expire_all()

    company = db_session.get(Company, "0000000001")
    assert company.name == "New 1"
    assert company.sector == "Technology"


def test_upsert_empty_rows_is_a_no_op(db_session: Session, db_engine: Engine) -> None:
    inserts = _count_inserts(db_engine)
    assert upsert_rows(db_session, Company, [], ["cik"], ["name"]) == 0
    assert inserts == []


def test_insert_rows_in_chunks(db_session: Session, db_engine: Engine) -> None:
    inserts = _count_inserts(db_engine)

    assert insert_rows(db_session, Company, _companies(1200)) == 1200
    assert len(inserts) == 3
    assert db_session.scalar(select(func.count()).select_from(Company)) == 1200


def test_insert_rows_empty_is_a_no_op(db_session: Session, db_engine: Engine) -> None:
    inserts = _count_inserts(db_engine)
    assert insert_rows(db_session, Company, []) == 0
    assert inserts == []
