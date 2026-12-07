"""Derive reconciliation status for documents and fields."""

from __future__ import annotations

from collections.abc import Sequence

from quorum.config import Settings, get_settings
from quorum.db.status import EntityStatus, FieldCheckStatus, FilingStatus


def filing_status(
    entity_status: EntityStatus,
    accession_found: bool,
    doc_type_conf: float | None,
    checks: Sequence[FieldCheckStatus],
    settings: Settings | None = None,
) -> FilingStatus:
    """A 10-K's filing status, first rule wins:

    1. entity UNMATCHED or no filing found -> UNMATCHED_ENTITY
    2. entity NEEDS_REVIEW or doc_type_conf < doc_conf_review (None counts as low) -> NEEDS_REVIEW
    3. any field MISMATCH -> MISMATCH
    4. at least verified_min_matches fields MATCH -> VERIFIED
    5. otherwise PARTIAL
    """
    cfg = (settings or get_settings()).reconcile
    if entity_status == EntityStatus.UNMATCHED or not accession_found:
        return FilingStatus.UNMATCHED_ENTITY
    if entity_status == EntityStatus.NEEDS_REVIEW or doc_type_conf is None or doc_type_conf < cfg.doc_conf_review:
        return FilingStatus.NEEDS_REVIEW
    if FieldCheckStatus.MISMATCH in checks:
        return FilingStatus.MISMATCH
    if sum(1 for c in checks if c == FieldCheckStatus.MATCH) >= cfg.verified_min_matches:
        return FilingStatus.VERIFIED
    return FilingStatus.PARTIAL
