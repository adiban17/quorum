"""quorum.eval.statement_pages_eval on a tmp manifest, rendered.jsonl and labels file."""

from __future__ import annotations

import json

import pytest

from extract_support import TenkSpec, tenk_pages, write_eval_dataset, write_labels
from quorum.config import Settings
from quorum.db.status import Statement
from quorum.eval.statement_pages_eval import evaluate_statement_pages, parse_pages, parse_statement
from quorum.simulator.files import DatasetError

A = TenkSpec("pkt_0001", "test", "ACME", "0000000001", "0000000001-24-000001", tenk_pages())
B = TenkSpec("pkt_0002", "test", "BETA", "0000000002", "0000000002-24-000001", tenk_pages())
TRAIN = TenkSpec("pkt_0003", "train", "GAMA", "0000000003", "0000000003-24-000001", tenk_pages())


def labels_for(spec: TenkSpec, balance: str = "6;7") -> list[tuple[str, str, str, str]]:
    return [
        (spec.ticker, spec.accession, "income", "5"),
        (spec.ticker, spec.accession, "balance", balance),
        (spec.ticker, spec.accession, "cash_flow", "8"),
    ]


def test_accuracy_per_statement(sec_settings: Settings) -> None:
    write_eval_dataset(sec_settings, [A, B, TRAIN])
    write_labels(sec_settings, labels_for(A) + labels_for(B, balance="6"))
    result = evaluate_statement_pages(sec_settings)

    assert result.errors == []
    assert result.path == sec_settings.project_root / "reports" / "statement_pages_eval.json"
    report = json.loads(result.path.read_text(encoding="utf-8"))
    assert report["test_10ks"] == 2 and report["evaluated_documents"] == 2
    assert report["statements"]["INCOME"]["first_page_accuracy"] == 1.0
    assert report["statements"]["BALANCE"]["first_page_accuracy"] == 1.0
    assert report["statements"]["BALANCE"]["exact_accuracy"] == 0.5  # B was labelled without the continuation
    assert report["statements"]["CASH_FLOW"]["exact_accuracy"] == 1.0
    assert len(report["rows"]) == 6


def test_accession_in_two_packets_counted_once(sec_settings: Settings) -> None:
    again = TenkSpec("pkt_0009", "test", A.ticker, A.cik, A.accession, tenk_pages())
    write_eval_dataset(sec_settings, [A, again])
    write_labels(sec_settings, labels_for(A))
    report = evaluate_statement_pages(sec_settings).report
    assert report["test_10ks"] == 1 and report["evaluated_documents"] == 1
    assert {row["packet_id"] for row in report["rows"]} == {"pkt_0001"}
    assert len(report["rows"]) == 3


def test_page_basis_mismatch_is_an_error(sec_settings: Settings) -> None:
    shifted = TenkSpec("pkt_0002", "test", B.ticker, B.cik, B.accession, tenk_pages(), rendered_pages=10)
    write_eval_dataset(sec_settings, [A, shifted])
    write_labels(sec_settings, labels_for(A) + labels_for(B))
    result = evaluate_statement_pages(sec_settings)
    assert [(e["accession"], e["error"]) for e in result.errors] == [
        (B.accession, "manifest range has 9 pages but the rendered 10-K PDF has 10")
    ]
    assert result.report["evaluated_documents"] == 1
    assert {row["accession"] for row in result.report["rows"]} == {A.accession}


def test_missing_rendered_pdf_is_an_error(sec_settings: Settings) -> None:
    write_eval_dataset(sec_settings, [A])
    (sec_settings.paths.pdf_dir / A.accession / "001_10-K.pdf").unlink()
    write_labels(sec_settings, labels_for(A))
    result = evaluate_statement_pages(sec_settings)
    assert len(result.errors) == 1 and "missing" in result.errors[0]["error"]


def test_labels_for_train_or_unknown_accessions_are_errors(sec_settings: Settings) -> None:
    write_eval_dataset(sec_settings, [A, TRAIN])
    write_labels(sec_settings, labels_for(A) + labels_for(TRAIN) + [("ZZZ", "x", "income", "oops")])
    result = evaluate_statement_pages(sec_settings)
    messages = sorted(e["error"] for e in result.errors)
    assert "not a test-split 10-K" in messages
    assert any("line" in m for m in messages)  # the unreadable pages value


def test_missing_labels_file_raises(sec_settings: Settings) -> None:
    write_eval_dataset(sec_settings, [A])
    with pytest.raises(DatasetError, match="statement_pages.csv"):
        evaluate_statement_pages(sec_settings)


def test_missing_manifest_raises(sec_settings: Settings) -> None:
    with pytest.raises(DatasetError):
        evaluate_statement_pages(sec_settings)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("45", [45]), ("45;46", [45, 46]), ("45, 46", [45, 46]), ("45-47", [45, 46, 47]), ("", []), (" 7 ", [7])],
)
def test_parse_pages(text: str, expected: list[int]) -> None:
    assert parse_pages(text) == expected


@pytest.mark.parametrize("text", ["x", "0", "5-3"])
def test_parse_pages_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_pages(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("income", Statement.INCOME), ("BALANCE", Statement.BALANCE), ("cash flow", Statement.CASH_FLOW),
     ("CASH_FLOW", Statement.CASH_FLOW), ("balance sheet", Statement.BALANCE)],
)
def test_parse_statement(text: str, expected: Statement) -> None:
    assert parse_statement(text) == expected
