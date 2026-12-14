"""list-10ks, label-template and eval-statement-pages on a filled-in template (tmp data only)."""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
from pathlib import Path

import pytest

from extract_support import TenkSpec, tenk_pages, write_eval_dataset
from quorum.cli import build_parser
from quorum.config import Settings
from quorum.eval.statement_pages_eval import evaluate_statement_pages, parse_pages
from quorum.eval.tenk_docs import labels_path, list_tenks, template_path
from quorum.simulator.files import DatasetError

A = TenkSpec("pkt_0001", "test", "ACME", "0000000001", "0000000001-24-000001", tenk_pages())
A_AGAIN = TenkSpec("pkt_0004", "test", "ACME", "0000000001", "0000000001-24-000001", tenk_pages())
B = TenkSpec("pkt_0002", "test", "BETA", "0000000002", "0000000002-24-000001", tenk_pages())
TRAIN = TenkSpec("pkt_0003", "train", "GAMA", "0000000003", "0000000003-24-000001", tenk_pages())


def _parse(*argv: str) -> argparse.Namespace:
    return build_parser().parse_args(list(argv))


@pytest.fixture
def dataset(sec_settings: Settings) -> Settings:
    write_eval_dataset(sec_settings, [A, B, TRAIN, A_AGAIN])
    return sec_settings


@pytest.fixture
def cli_logs(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger="quorum.cli")
    return caplog


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- list-10ks


def test_list_tenks_each_accession_once(dataset: Settings) -> None:
    listings = list_tenks(dataset, "test")
    assert [(item.doc.accession, item.doc.packet_id) for item in listings] == [
        (A.accession, "pkt_0001"),
        (B.accession, "pkt_0002"),
    ]
    first = listings[0]
    assert first.pdf_path == (dataset.paths.pdf_dir / A.accession / "001_10-K.pdf").resolve()
    assert first.pdf_path.is_absolute() and first.pdf_pages == 9
    assert (first.doc.start_page, first.doc.end_page, first.doc.report_date) == (1, 9, "2024-09-28")


def test_list_10ks_command(dataset: Settings, cli_logs: pytest.LogCaptureFixture) -> None:
    args = _parse("list-10ks", "--split", "train")
    assert args.handler(args, dataset) == 0
    lines = [r.getMessage() for r in cli_logs.records]
    assert len(lines) == 2 and "1 train-split 10-Ks" in lines[-1]
    line = lines[0]
    expected_pdf = str((dataset.paths.pdf_dir / TRAIN.accession / "001_10-K.pdf").resolve())
    for part in ("GAMA", TRAIN.accession, "2024-09-28", expected_pdf, "pages=9", "pkt_0003 p1-9"):
        assert part in line


def test_list_10ks_missing_rendered_pdf(dataset: Settings, cli_logs: pytest.LogCaptureFixture) -> None:
    (dataset.paths.pdf_dir / B.accession / "001_10-K.pdf").unlink()
    args = _parse("list-10ks", "--split", "test")
    assert args.handler(args, dataset) == 0
    assert "pages=missing" in cli_logs.text


def test_list_10ks_requires_split() -> None:
    with pytest.raises(SystemExit):
        _parse("list-10ks")


def test_list_10ks_without_manifest(sec_settings: Settings) -> None:
    args = _parse("list-10ks", "--split", "test")
    with pytest.raises(DatasetError):
        args.handler(args, sec_settings)


# --------------------------------------------------------------------------- label-template


def test_label_template_rows(dataset: Settings, cli_logs: pytest.LogCaptureFixture) -> None:
    args = _parse("label-template")
    assert args.handler(args, dataset) == 0
    path = template_path(dataset)
    assert path == dataset.paths.data_dir / "labels" / "statement_pages_template.csv"
    rows = _read(path)
    assert list(rows[0]) == ["ticker", "accession", "statement", "pages", "pdf_path"]
    assert [(r["ticker"], r["statement"]) for r in rows] == [
        ("ACME", "INCOME"), ("ACME", "BALANCE"), ("ACME", "CASH_FLOW"),
        ("BETA", "INCOME"), ("BETA", "BALANCE"), ("BETA", "CASH_FLOW"),
    ]  # test split only, each accession once
    assert all(r["pages"] == "" for r in rows)
    assert rows[0]["pdf_path"] == str((dataset.paths.pdf_dir / A.accession / "001_10-K.pdf").resolve())
    assert "6 rows (2 test 10-Ks)" in cli_logs.text


def test_label_template_never_touches_labels_and_needs_force(dataset: Settings) -> None:
    labels = labels_path(dataset)
    labels.parent.mkdir(parents=True, exist_ok=True)
    labels.write_text("ticker,accession,statement,pages\nACME,x,income,5\n", encoding="utf-8")
    before = labels.read_bytes()

    args = _parse("label-template")
    assert args.handler(args, dataset) == 0
    template = template_path(dataset)
    template.write_text("my edits\n", encoding="utf-8")

    assert args.handler(args, dataset) == 1  # refuses: the template exists
    assert template.read_text(encoding="utf-8") == "my edits\n"

    forced = _parse("label-template", "--force")
    assert forced.handler(forced, dataset) == 0
    assert len(_read(template)) == 6
    assert labels.read_bytes() == before


# --------------------------------------------------------------------------- eval on a filled-in template


def test_eval_accepts_template_columns_and_empty_pages(dataset: Settings) -> None:
    args = _parse("label-template")
    args.handler(args, dataset)
    rows = _read(template_path(dataset))
    filled = {("ACME", "INCOME"): "5", ("ACME", "BALANCE"): "6;7", ("BETA", "CASH_FLOW"): "none"}
    for row in rows:
        row["pages"] = filled.get((row["ticker"], row["statement"]), "")
    labels = labels_path(dataset)
    with labels.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = evaluate_statement_pages(dataset)
    assert result.errors == []
    report = result.report
    assert report["evaluated_documents"] == 2
    assert len(report["rows"]) == 3
    assert report["statements"]["INCOME"]["labelled"] == 1
    assert report["statements"]["BALANCE"]["exact_accuracy"] == 1.0
    # BETA's cash flow statement is on page 8, so "none" (not in the document) is scored as wrong.
    assert report["statements"]["CASH_FLOW"]["first_page_accuracy"] == 0.0
    assert sorted((r["ticker"], r["statement"]) for r in report["unlabelled_rows"]) == [
        ("ACME", "CASH_FLOW"), ("BETA", "BALANCE"), ("BETA", "INCOME"),
    ]


def test_template_copied_unfilled_scores_nothing(dataset: Settings) -> None:
    args = _parse("label-template")
    args.handler(args, dataset)
    shutil.copy(template_path(dataset), labels_path(dataset))
    result = evaluate_statement_pages(dataset)
    assert result.errors == []
    assert result.report["evaluated_documents"] == 0 and len(result.report["unlabelled_rows"]) == 6
    assert result.report["unlabelled"] == [A.accession, B.accession]


@pytest.mark.parametrize("text", ["none", "NONE", "n/a", "-"])
def test_not_present_pages(text: str) -> None:
    assert parse_pages(text) == []


def test_two_rendered_mains_pick_the_one_matching_the_manifest(dataset: Settings) -> None:
    """ADBE files its 10-K as HTML and as a PDF copy: both are main rows; the packet holds the HTML one."""
    from extract_support import save_pdf
    from quorum.simulator.files import read_jsonl, write_jsonl
    from quorum.simulator.render import RENDER_FIELDS, RENDER_OPTIONAL, rendered_path

    rows = read_jsonl(rendered_path(dataset), RENDER_FIELDS, RENDER_OPTIONAL)
    original = next(r for r in rows if r["accession"] == A.accession)
    copy_path = f"{A.accession}/002_10-K.pdf"
    save_pdf(dataset.paths.pdf_dir / copy_path, [["garbled copy"]] * 5)
    rows.append({**original, "sequence": 2, "pdf_path": copy_path, "page_count": 5})
    write_jsonl(rendered_path(dataset), rows)

    listing = next(item for item in list_tenks(dataset, "test") if item.doc.accession == A.accession)
    assert listing.pdf_path == (dataset.paths.pdf_dir / A.accession / "001_10-K.pdf").resolve()
    assert listing.pdf_pages == 9
