"""Tests for quorum.reconcile.status.filing_status: each rule and their order."""

from __future__ import annotations

import pytest

from quorum.config import Settings
from quorum.db.status import EntityStatus, FieldCheckStatus, FilingStatus
from quorum.reconcile.status import filing_status

M, X, NI, NE = (
    FieldCheckStatus.MATCH,
    FieldCheckStatus.MISMATCH,
    FieldCheckStatus.NOT_IN_SEC,
    FieldCheckStatus.NOT_EXTRACTED,
)
ALL_MATCH = [M] * 6


def test_unmatched_entity(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.UNMATCHED, True, 0.99, ALL_MATCH, sec_settings) == FilingStatus.UNMATCHED_ENTITY


def test_no_filing_is_unmatched_entity(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.MATCHED, False, 0.99, ALL_MATCH, sec_settings) == FilingStatus.UNMATCHED_ENTITY


def test_rule_1_beats_rule_2(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.UNMATCHED, False, 0.1, [X], sec_settings) == FilingStatus.UNMATCHED_ENTITY
    assert filing_status(EntityStatus.NEEDS_REVIEW, False, 0.9, [], sec_settings) == FilingStatus.UNMATCHED_ENTITY


def test_entity_needs_review(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.NEEDS_REVIEW, True, 0.99, ALL_MATCH, sec_settings) == FilingStatus.NEEDS_REVIEW


@pytest.mark.parametrize(("conf", "expected"), [(0.59, FilingStatus.NEEDS_REVIEW), (0.6, FilingStatus.VERIFIED)])
def test_doc_type_conf_threshold(sec_settings: Settings, conf: float, expected: FilingStatus) -> None:
    assert filing_status(EntityStatus.MATCHED, True, conf, ALL_MATCH, sec_settings) == expected


def test_missing_doc_type_conf_counts_as_low(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.MATCHED, True, None, ALL_MATCH, sec_settings) == FilingStatus.NEEDS_REVIEW


def test_rule_2_beats_mismatch(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.MATCHED, True, 0.3, [X] * 6, sec_settings) == FilingStatus.NEEDS_REVIEW


def test_any_mismatch(sec_settings: Settings) -> None:
    assert filing_status(EntityStatus.MATCHED, True, 0.9, [M, M, M, M, M, X], sec_settings) == FilingStatus.MISMATCH


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        ([M, M, M, M, M, M], FilingStatus.VERIFIED),
        ([M, M, M, M, M, NI], FilingStatus.VERIFIED),
        ([M, M, M, M, M, NE], FilingStatus.VERIFIED),
        ([M, M, M, M, NI, NE], FilingStatus.PARTIAL),
        ([NI] * 6, FilingStatus.PARTIAL),
        ([], FilingStatus.PARTIAL),
    ],
)
def test_verified_needs_min_matches_else_partial(
    sec_settings: Settings, checks: list[FieldCheckStatus], expected: FilingStatus
) -> None:
    assert filing_status(EntityStatus.MATCHED, True, 0.9, checks, sec_settings) == expected
