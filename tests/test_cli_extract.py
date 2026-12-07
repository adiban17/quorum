"""quorum.cli_extract handlers, run in-process with tmp settings (never the real data folder)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from extract_support import (
    TenkSpec,
    add_acme,
    packet_document,
    save_pdf,
    tenk_pages,
    write_eval_dataset,
    write_labels,
)
from quorum import cli_extract
from quorum.cli import build_parser
from quorum.config import Settings
from quorum.extract.stage import extract_document
from quorum.reconcile.entity import clear_name_cache

SPEC = TenkSpec("pkt_0001", "train", "ACME", "0000320193", "0000320193-24-000123", tenk_pages())


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    clear_name_cache()
    yield
    clear_name_cache()


def _parse(*argv: str) -> argparse.Namespace:
    return build_parser().parse_args(list(argv))


@pytest.fixture
def cli_logs(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger="quorum.cli")
    return caplog


def test_extract_doc_prints_fields(tmp_path: Path, sec_settings: Settings, cli_logs: pytest.LogCaptureFixture) -> None:
    pdf = save_pdf(tmp_path / "acme.pdf", [["cover letter"], *tenk_pages()])
    args = _parse("extract-doc", "--pdf", str(pdf), "--pages", "2-10")
    assert args.handler(args, sec_settings) == 0
    text = cli_logs.text
    assert "INCOME" in text and "pages 6" in text and "BALANCE" in text and "pages 7, 8" in text
    assert "revenue" in text and "391,035,000,000" in text and "6.08" in text and "label='Total net sales'" in text
    assert "period_end" in text and "2024-09-28" in text


def test_extract_doc_errors(tmp_path: Path, sec_settings: Settings, cli_logs: pytest.LogCaptureFixture) -> None:
    args = _parse("extract-doc", "--pdf", str(tmp_path / "missing.pdf"))
    assert args.handler(args, sec_settings) == 1
    pdf = save_pdf(tmp_path / "short.pdf", [["one page"]])
    args = _parse("extract-doc", "--pdf", str(pdf), "--pages", "1-3")
    assert args.handler(args, sec_settings) == 1


@pytest.mark.parametrize("bad", ["0-3", "5-2", "a-b", "x"])
def test_page_range_rejects(bad: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli_extract.page_range(bad)


def test_page_range() -> None:
    assert cli_extract.page_range("3-9") == (3, 9)
    assert cli_extract.page_range("4") == (4, 4)


def test_eval_extract_split_flag(
    db_engine: Engine, db_session: Session, sec_settings: Settings, monkeypatch: pytest.MonkeyPatch,
    cli_logs: pytest.LogCaptureFixture,
) -> None:
    add_acme(db_session, SPEC.cik, SPEC.accession)
    db_session.commit()
    write_eval_dataset(sec_settings, [SPEC])
    sec_settings.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
    sec_settings.paths.db_path.touch()
    monkeypatch.setattr(cli_extract, "get_engine", lambda: db_engine)

    args = _parse("eval-extract")
    assert args.split == "train"
    assert args.handler(args, sec_settings) == 0
    assert (sec_settings.project_root / "reports" / "extract_eval_train.json").is_file()
    assert "eval-extract (train): 1/1" in cli_logs.text

    args = _parse("eval-extract", "--split", "test")
    assert args.handler(args, sec_settings) == 0
    assert (sec_settings.project_root / "reports" / "extract_eval.json").is_file()


def test_eval_extract_without_database(sec_settings: Settings) -> None:
    args = _parse("eval-extract", "--split", "test")
    assert args.handler(args, sec_settings) == 2


def test_eval_statement_pages(sec_settings: Settings, cli_logs: pytest.LogCaptureFixture) -> None:
    spec = TenkSpec("pkt_0001", "test", "ACME", "0000320193", "0000320193-24-000123", tenk_pages())
    write_eval_dataset(sec_settings, [spec])
    write_labels(sec_settings, [("ACME", spec.accession, "income", "5"), ("ACME", spec.accession, "balance", "9")])
    args = _parse("eval-statement-pages")
    assert args.handler(args, sec_settings) == 0
    assert "INCOME" in cli_logs.text and "100.0%" in cli_logs.text and "0.0%" in cli_logs.text


def test_export_excel(
    db_engine: Engine, db_session: Session, sec_settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    add_acme(db_session)
    document = packet_document(db_session, sec_settings)
    extract_document(db_session, document.id, sec_settings)
    db_session.commit()
    sec_settings.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
    sec_settings.paths.db_path.touch()
    monkeypatch.setattr(cli_extract, "get_engine", lambda: db_engine)
    out = tmp_path / "book.xlsx"
    args = _parse("export-excel", "--out", str(out))
    assert args.handler(args, sec_settings) == 0
    assert out.is_file()
