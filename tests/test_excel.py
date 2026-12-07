"""quorum.export.excel: one row per 10-K with email subject, packet, company, form, period, figures, status."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from extract_support import add_acme, packet_document
from quorum.config import Settings
from quorum.export.excel import COLUMNS, default_path, export_extractions
from quorum.extract.stage import extract_document
from quorum.reconcile.entity import clear_name_cache
from quorum.reconcile.stage import reconcile_document
from reconcile_support import add_document


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    clear_name_cache()
    yield
    clear_name_cache()


def test_export(db_session: Session, sec_settings: Settings, tmp_path: Path) -> None:
    add_acme(db_session)
    reconciled = packet_document(db_session, sec_settings, subdir="1")
    extract_document(db_session, reconciled.id, sec_settings)
    reconcile_document(db_session, reconciled.id, sec_settings)
    extracted_only = packet_document(db_session, sec_settings, subdir="2")
    extract_document(db_session, extracted_only.id, sec_settings)
    add_document(db_session, "8-K")  # not a 10-K: no row

    path = tmp_path / "out" / "extractions.xlsx"
    assert export_extractions(db_session, path) == 2
    frame = pd.read_excel(path)
    assert list(frame.columns) == list(COLUMNS)

    first, second = frame.iloc[0], frame.iloc[1]
    assert first.document_id == reconciled.id
    assert first.email_subject.startswith("packet ") and first.attachment == "scan.pdf"
    assert first.company == "Acme Corporation"  # the matched registry name
    assert first.form == "10-K" and first.period_end == "2024-09-28"
    assert first.revenue == 391_035e6 and first.eps_diluted == 6.08
    assert first.filing_status == "VERIFIED"
    assert second.company == "ACME CORPORATION"  # not reconciled: the extracted name
    assert pd.isna(second.filing_status)


def test_export_empty(db_session: Session, tmp_path: Path) -> None:
    path = tmp_path / "x.xlsx"
    assert export_extractions(db_session, path) == 0
    assert list(pd.read_excel(path).columns) == list(COLUMNS)


def test_default_path(sec_settings: Settings) -> None:
    assert default_path(sec_settings) == sec_settings.project_root / "reports" / "extractions.xlsx"
