"""Tests for quorum.eval.split_diagnose and the diagnose-split command (synthetic data under tmp_path)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine

from quorum import cli
from quorum.config import Settings, SplitSettings
from quorum.eval.split_data import load_split_packets
from quorum.eval.split_diagnose import (
    REPORT_NAME,
    diagnose,
    diagnose_packet,
    format_report,
    has_edgar_line,
    scan_edgar_headers,
)
from quorum.eval.train_splitter import train_splitter
from quorum.pdfutils.pages import PageFeatures, extract_page_features
from quorum.simulator.download import CATALOG_FIELDS
from quorum.simulator.files import DatasetError, write_jsonl
from quorum.simulator.render import rendered_path
from split_support import body, exhibit, full_packet, write_manifest, write_pdf


class FixedSplitter:
    method = "fixed"

    def __init__(self, starts: list[int]) -> None:
        self.starts = starts

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        return self.starts


def test_diagnose_packet_describes_each_error(sec_settings: Settings) -> None:
    write_manifest(sec_settings, [full_packet("pkt_0001", "test", "ACME")])  # starts 0, 6, 7, 9
    (packet,) = load_split_packets(sec_settings, "test")
    pages = extract_page_features(packet.path)
    probs = np.linspace(0.0, 0.9, len(pages) - 1)

    diagnosis = diagnose_packet(packet, pages, FixedSplitter([0, 3, 6, 9]), "fixed", probs)

    assert diagnosis.true_starts == [0, 6, 7, 9] and diagnosis.predicted == [0, 3, 6, 9]
    assert (diagnosis.false_starts, diagnosis.missed_starts) == (1, 1)
    false_start, missed = diagnosis.errors
    assert (false_start.error, false_start.page) == ("false start", 3)
    assert false_start.probability == pytest.approx(probs[2])
    assert false_start.footer == 4
    assert false_start.top_lines[0] == "ACME Corporation annual report" and len(false_start.top_lines) == 3
    assert false_start.signals == ()
    assert (missed.error, missed.page) == ("missed start", 7)
    assert missed.signals == ("certification",)

    lines = format_report([diagnosis], [], None, has_model=True)
    text = "\n".join(lines)
    assert "## pkt_0001 (full, 11 pages)" in text
    assert "### fixed: 1 false starts, 1 missed starts" in text
    assert "- true starts: 1, 7, 8, 10" in text
    assert f"| false start | 4 [3] | {probs[2]:.2f} | - | 4 | ACME Corporation annual report / " in text
    assert "| missed start | 8 [7] |" in text and "| certification | - | CERTIFICATION OF" in text
    assert "Not scanned yet" in text


def test_no_probability_without_a_model(sec_settings: Settings) -> None:
    write_manifest(sec_settings, [full_packet("pkt_0001", "test", "ACME")])
    (packet,) = load_split_packets(sec_settings, "test")
    pages = extract_page_features(packet.path)
    diagnosis = diagnose_packet(packet, pages, FixedSplitter([0]), "fixed", None)
    assert all(e.probability is None for e in diagnosis.errors)
    assert "| missed start | 7 [6] | n/a |" in "\n".join(format_report([diagnosis], [], None, False))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("EX-10.28 3 nke-5312025exhibit1028.htm EX-10.28\nExecution Version", True),
        ("Body\nEX-21 4 nke-5312025exhibit21.htm EX-21", True),
        ("10-K 1 aapl-20250927.htm 10-K", True),
        ("10-K/A 1 x-20240101.txt", True),
        ("EXHIBIT 21\nSubsidiaries", False),
        ("EX-21 Subsidiaries of the registrant", False),
        ("Form 10-K 2025 annual report.htm", False),
    ],
)
def test_has_edgar_line(text: str, expected: bool) -> None:
    assert has_edgar_line(text) is expected


def _rendered_row(ticker: str, doc_type: str, pdf_path: str, pages: int) -> dict:
    row = {name: None for name in CATALOG_FIELDS}
    row.update(
        {
            "cik": "0000000001",
            "ticker": ticker,
            "doc_type": doc_type,
            "raw_type": doc_type,
            "is_main": False,
            "accession": "a",
            "form": "10-K",
            "sequence": 1,
            "filename": "f.htm",
            "path": "f.htm",
        }
    )
    row.update({"pdf_path": pdf_path, "page_count": pages, "status": "ok", "error": None})
    return row


def write_rendered(settings: Settings) -> None:
    pdf_dir = settings.paths.pdf_dir
    wrapper = [("EX-21 4 acme-20250531exhibit21.htm EX-21", 9.0), ("SUBSIDIARIES OF THE REGISTRANT", 12.0)]
    write_pdf(pdf_dir / "a/ex21.pdf", [wrapper, body("ACME", 2)])
    write_pdf(pdf_dir / "a/10k.pdf", [body("ACME", 1), body("ACME", 2), [("10-K 1 acme.htm 10-K", 9.0)]])
    write_pdf(pdf_dir / "b/ex21.pdf", [exhibit("21", "Subsidiaries", "BETA")])
    rows = [
        _rendered_row("ACME", "EX-21", "a/ex21.pdf", 2),
        _rendered_row("ACME", "10-K", "a/10k.pdf", 3),
        _rendered_row("BETA", "EX-21", "b/ex21.pdf", 1),
        _rendered_row("BETA", "EX-99", "b/missing.pdf", 1),
        {**_rendered_row("BETA", "EX-31", "b/x.pdf", 1), "status": "failed"},
    ]
    write_jsonl(rendered_path(settings), rows)


def test_scan_edgar_headers(sec_settings: Settings) -> None:
    write_rendered(sec_settings)

    scan = scan_edgar_headers(sec_settings)

    assert scan["totals"] == {"documents": 3, "documents_first_page": 1, "pages": 6, "pages_with_line": 2}
    by_type = {r["doc_type"]: r for r in scan["by_doc_type"]}
    assert by_type["EX-21"] == {
        "doc_type": "EX-21",
        "documents": 2,
        "documents_first_page": 1,
        "pages": 3,
        "pages_with_line": 1,
    }
    assert by_type["10-K"]["documents_first_page"] == 0 and by_type["10-K"]["pages_with_line"] == 1
    by_ticker = {r["ticker"]: r for r in scan["by_ticker"]}
    assert by_ticker["ACME"]["pages_with_line"] == 2 and by_ticker["BETA"]["pages_with_line"] == 0
    assert len(scan["errors"]) == 1 and "missing.pdf" in scan["errors"][0]


def test_diagnose_writes_the_report(sec_settings: Settings) -> None:
    write_manifest(
        sec_settings,
        [full_packet(f"pkt_{i:04d}", "train", t) for i, t in enumerate(("AAA", "BBB", "CCC"), start=1)]
        + [full_packet("pkt_0004", "test", "TTT")],
    )
    write_rendered(sec_settings)
    train_splitter(sec_settings)

    result = diagnose(sec_settings, ["pkt_0004", "pkt_0002", "pkt_9999"], edgar_scan=True)

    assert result.unknown == ["pkt_9999"]
    assert [(d.packet_id, d.method) for d in result.diagnoses] == [
        (pid, m) for pid in ("pkt_0004", "pkt_0002") for m in ("rules", "pairwise", "hybrid")
    ]
    reports = sec_settings.project_root / "reports"
    text = (reports / REPORT_NAME).read_text()
    assert result.report_path == reports / REPORT_NAME
    assert text.splitlines() == result.lines
    assert "Unknown packet ids: pkt_9999" in text
    assert "## EDGAR wrapper lines (known dataset artifact)" in text
    assert "1 of 3 rendered documents have the line on their first page; 2 of 6 pages carry it." in text
    assert json.loads((reports / "edgar_header_artifact.json").read_text())["totals"]["documents"] == 3

    again = diagnose(sec_settings, ["pkt_0004"], method="rules")  # reuses the saved scan
    assert [d.method for d in again.diagnoses] == ["rules"]
    assert again.edgar is not None and again.edgar["totals"]["pages_with_line"] == 2


def test_diagnose_method_without_model(sec_settings: Settings) -> None:
    write_manifest(sec_settings, [full_packet("pkt_0001", "test", "TTT")])
    for method in ("pairwise", "hybrid"):
        with pytest.raises(DatasetError, match=f"--method {method}"):
            diagnose(sec_settings, ["pkt_0001"], method=method)
    result = diagnose(sec_settings, ["pkt_0001"])  # rules only, probabilities n/a
    assert [d.method for d in result.diagnoses] == ["rules"]
    assert "(no model: n/a)" in result.lines[2]


def test_diagnose_cli(
    sec_settings: Settings,
    db_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = sec_settings.model_copy(update={"split": SplitSettings(method="rules")})
    write_manifest(settings, [full_packet("pkt_0001", "test", "TTT")])
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _log_dir: Path("unused"))

    with caplog.at_level(logging.INFO, logger="quorum.cli"):
        assert cli.main(["diagnose-split", "--packet", "pkt_0001", "--method", "rules"]) == cli.EXIT_OK
        assert cli.main(["diagnose-split", "--packet", "pkt_0001", "nope"]) == cli.EXIT_FAILURES
        assert cli.main(["diagnose-split", "--packet", "pkt_0001", "--method", "hybrid"]) == cli.EXIT_CONFIG
    messages = [r.getMessage() for r in caplog.records if r.name == "quorum.cli"]
    assert "# Split error analysis" in messages
    assert any(m.startswith("diagnose-split: report ") for m in messages)
    assert "diagnose-split: unknown packet ids: nope" in messages
    assert (settings.project_root / "reports" / REPORT_NAME).is_file()
