"""Guards the stored status values: renaming one would break rows already in the database."""

from __future__ import annotations

from enum import StrEnum

import pytest

from quorum.db.status import (
    Decision,
    EmailSource,
    EntityStatus,
    EventStatus,
    ExtractionMethod,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Queue,
    Statement,
)

EXPECTED: list[tuple[type[StrEnum], list[str]]] = [
    (PacketStatus, ["RECEIVED", "SPLIT", "CLASSIFIED", "EXTRACTED", "RECONCILED", "ROUTED", "FAILED"]),
    (Statement, ["INCOME", "BALANCE", "CASH_FLOW"]),
    (ExtractionMethod, ["rules", "llm", "human"]),
    (EntityStatus, ["MATCHED", "NEEDS_REVIEW", "UNMATCHED"]),
    (
        FilingStatus,
        ["VERIFIED", "PARTIAL", "MISMATCH", "UNMATCHED_ENTITY", "NEEDS_REVIEW", "NOT_APPLICABLE"],
    ),
    (FieldCheckStatus, ["MATCH", "MISMATCH", "NOT_IN_SEC", "NOT_EXTRACTED"]),
    (Queue, ["auto_cleared", "review"]),
    (Decision, ["approved", "rejected", "corrected"]),
    (EventStatus, ["started", "ok", "failed", "heartbeat"]),
    (EmailSource, ["imap", "eml"]),
]


@pytest.mark.parametrize(("enum_cls", "values"), EXPECTED)
def test_enum_values(enum_cls: type[StrEnum], values: list[str]) -> None:
    assert [m.value for m in enum_cls] == values


@pytest.mark.parametrize(("enum_cls", "values"), EXPECTED)
def test_members_compare_equal_to_their_string(enum_cls: type[StrEnum], values: list[str]) -> None:
    for member, value in zip(enum_cls, values, strict=True):
        assert member == value and str(member) == value
