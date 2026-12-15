"""results-summary (quorum.cli_results): synthetic reports and a synthetic database under tmp_path only."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from pipeline_support import make_settings
from quorum.cli import build_parser
from quorum.cli_results import (
    REPORTS,
    load_limitations,
    load_reports,
    read_pipeline_counts,
    table,
    write_results_summary,
)
from quorum.config import Settings
from quorum.db.models import Assignment, Attachment, Document, Email, FieldCheck, Packet, Reconciliation
from quorum.db.session import init_db, make_engine
from quorum.db.status import (
    Decision,
    EmailSource,
    EntityStatus,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Queue,
)

NOW = datetime(2026, 12, 15, 9, 0, tzinfo=UTC)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


def _metrics(f1: float, **extra: float) -> dict:
    return {"packets": 10, "precision": f1, "recall": f1, "f1": f1, "exact_match": f1 - 0.1, **extra}


def _split_block(f1: float, **extra: float) -> dict:
    return {
        "overall": _metrics(f1, **extra),
        "by_kind": {"full": _metrics(f1, **extra), "single": _metrics(1.0, **extra)},
    }


def _classify_block(macro_f1: float) -> dict:
    return {
        "documents": 50,
        "accuracy": 0.98,
        "macro_f1": macro_f1,
        "per_class": [{"class": "10-K", "precision": 1.0, "recall": 0.9, "f1": 0.947, "support": 10}],
        "top_confusions": [{"true": "10-K", "predicted": "10-Q", "count": 1}],
        "review": {
            "threshold": 0.6,
            "below": 4,
            "below_share": 0.08,
            "accuracy_confident": 1.0,
            "accuracy_below": 0.75,
        },
    }


def _extract(split: str, accuracy: float) -> dict:
    field = {
        "match": 8,
        "mismatch": 1,
        "not_in_sec": 0,
        "not_extracted": 1,
        "accuracy": accuracy,
        "misses_page_finder": 1,
        "misses_row_matching": 1,
    }
    return {
        "split": split,
        "documents": 10,
        "evaluated_documents": 10,
        "fields": {"revenue": field, "net_income": {**field, "accuracy": accuracy - 0.2}},
        "cover": {"company_name": {"correct": 9, "total": 10, "accuracy": 0.9}},
        "errors": [],
    }


REPORT_DATA = {
    "split_ablation": {
        "folds": 5,
        "oof_packets": 42,
        "excluded_bundles": 3,
        "variants": [
            {
                "variant": "baseline",
                "features": 19,
                "threshold": 0.3,
                "precision": 0.9,
                "recall": 0.9,
                "f1": 0.9,
                "exact_match": 0.8,
                "chosen": False,
            },
            {
                "variant": "c_balanced",
                "features": 19,
                "threshold": 0.85,
                "precision": 0.97,
                "recall": 0.96,
                "f1": 0.965,
                "exact_match": 0.9,
                "chosen": True,
            },
        ],
        "chosen_variant": "c_balanced",
        "pairwise_threshold": 0.85,
        "hybrid": {"veto_threshold": 0.5, "strong_threshold": 0.99},
        "validation": {"rules": _split_block(0.911), "pairwise": _split_block(0.965)},
        "recommended_method": "pairwise",
    },
    "split_eval": {
        "split": "test",
        "packets": 12,
        "packet_errors": 0,
        "methods": {
            "rules": _split_block(0.874, seconds_per_packet=0.0123),
            "pairwise": _split_block(0.918, seconds_per_packet=0.0455),
        },
    },
    "classify_cv": {
        "documents": 50,
        "companies": 6,
        "duplicates_dropped": 2,
        "folds": 5,
        "chosen_c": 1.0,
        "oof": _classify_block(0.981),
    },
    "classify_eval": {
        "model_trained_at": "2026-12-14T20:29:24+00:00",
        "c": 1.0,
        "test": _classify_block(0.99),
        "errors": [],
    },
    "extract_eval_train": _extract("train", 0.95),
    "extract_eval": _extract("test", 0.85),
}


def _write_reports(root: Path, keys: list[str] | None = None) -> None:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for key in keys or list(REPORT_DATA):
        (reports / REPORTS[key][0]).write_text(json.dumps(REPORT_DATA[key]), encoding="utf-8")


def _packet(session: Session, n: int, status: PacketStatus, **packet: object) -> Packet:
    email = Email(
        message_id=f"<r-{n}@quorum.test>",
        sender="s@example.com",
        subject=f"packet {n}",
        received_at=NOW,
        source=EmailSource.EML,
        raw_path=f"inbox/{n}/raw.eml",
    )
    attachment = Attachment(
        email=email,
        filename=f"scan{n:04d}.pdf",
        sha256=f"{n:064x}",
        mime="application/pdf",
        size_bytes=100,
        path=f"inbox/{n}/1_scan.pdf",
        is_pdf=True,
    )
    result = Packet(attachment=attachment, path=attachment.path, page_count=4, status=status, **packet)
    session.add(email)
    session.flush()
    return result


def _document(session: Session, packet: Packet, index: int = 1) -> Document:
    document = Document(
        packet=packet,
        doc_index=index,
        start_page=1,
        end_page=2,
        path=f"processed/{packet.id}/{index}.pdf",
        split_method="rules",
        doc_type="10-K",
    )
    session.add(document)
    session.flush()
    return document


def _build_db(settings: Settings) -> Path:
    db_path = settings.paths.db_path
    engine = make_engine(db_path)
    init_db(engine)
    with Session(engine) as session:
        routed = _packet(session, 1, PacketStatus.ROUTED)
        _packet(session, 2, PacketStatus.ROUTED)
        _packet(
            session,
            3,
            PacketStatus.FAILED,
            current_stage="extract",
            error=f"extract: ValueError: bad table in {settings.project_root.as_posix()}/data/x.pdf",
        )
        _packet(session, 4, PacketStatus.RECEIVED)
        verified = _document(session, routed, 1)
        mismatch = _document(session, routed, 2)
        for document, status, checks in (
            (verified, FilingStatus.VERIFIED, [FieldCheckStatus.MATCH] * 5 + [FieldCheckStatus.NOT_IN_SEC]),
            (mismatch, FilingStatus.MISMATCH, [FieldCheckStatus.MATCH, FieldCheckStatus.MISMATCH]),
        ):
            reconciliation = Reconciliation(
                document=document, entity_status=EntityStatus.MATCHED, filing_status=status
            )
            session.add(reconciliation)
            for i, check in enumerate(checks):
                session.add(FieldCheck(reconciliation=reconciliation, field=f"f{i}", status=check))
        session.add_all(
            [
                Assignment(document=verified, analyst_id="an01", queue=Queue.AUTO_CLEARED),
                Assignment(document=mismatch, analyst_id="an01", queue=Queue.REVIEW, reviewer_id="rv01"),
                Assignment(
                    document=mismatch, analyst_id="zz99", queue=Queue.REVIEW, decision=Decision.APPROVED
                ),
            ]
        )
        session.commit()
    engine.dispose()
    return db_path


def test_nothing_run_yet(settings: Settings) -> None:
    out, reports, counts = write_results_summary(settings, now=NOW)
    assert out == settings.project_root / "docs" / "results.md"
    text = out.read_text(encoding="utf-8")
    assert all(report.note == "not run" for report in reports.values())
    assert text.count("_Not run._") == len(REPORTS)
    assert "| Split (boundary F1, recommended method) | not run | not run |" in text
    assert "_Database not found._" in text
    assert counts.note == "database not found"
    assert not settings.paths.db_path.exists()  # never created
    assert "_None recorded._" in text  # no docs/decisions.md under the tmp root


def test_full_summary(settings: Settings) -> None:
    _write_reports(settings.project_root)
    _build_db(settings)
    out, _reports, counts = write_results_summary(settings, now=NOW)
    text = out.read_text(encoding="utf-8")

    assert text.startswith("# Quorum results\n\nGenerated 2026-12-15T09:00:00+00:00")
    assert "| Split (boundary F1, recommended method) | 0.965 | 0.918 |" in text
    assert "| Classify (macro-F1) | 0.981 | 0.990 |" in text
    assert "| Extract (mean field accuracy) | 0.850 | 0.750 |" in text
    assert "Source: `reports/split_ablation.json` (`train-splitter`)." in text
    assert "| c_balanced | 19 | 0.85 | 0.970 | 0.960 | 0.965 | 0.900 | yes |" in text
    assert "| pairwise | 10 | 0.918 | 0.918 | 0.918 | 0.818 | 0.0455 |" in text
    assert "| pairwise | single | 10 | 1.000 | 1.000 | 1.000 | 0.900 |" in text
    assert "| 10-K | 1.000 | 0.900 | 0.947 | 10 |" in text
    assert "Top confusions (true -> predicted): 10-K -> 10-Q (1)." in text
    assert "| revenue | 8 | 1 | 1 | 0 | 0.950 | 1 | 1 |" in text
    assert "| company_name | 9 | 10 | 0.900 |" in text

    assert counts.packets == {
        "RECEIVED": 1,
        "SPLIT": 0,
        "CLASSIFIED": 0,
        "EXTRACTED": 0,
        "RECONCILED": 0,
        "ROUTED": 2,
        "FAILED": 1,
    }
    assert "Packets by status (4 in all):" in text
    assert "| ROUTED | 2 |" in text and "| FAILED | 1 |" in text
    # the absolute project path in the error is shown relative to the project
    assert "| 3 | scan0003.pdf | extract | extract: ValueError: bad table in data/x.pdf |" in text
    assert "| VERIFIED | 1 |" in text and "| MISMATCH | 1 |" in text and "| NOT_APPLICABLE | 0 |" in text
    assert counts.field_checks["MATCH"] == 6 and counts.field_checks["MISMATCH"] == 1
    assert "| NOT_IN_SEC | 1 |" in text
    # an01 is Maya Okafor in config/analysts.csv; an unknown id is shown as itself
    assert "| Maya Okafor | an01 | auto_cleared | 1 | 1 |" in text
    assert "| Maya Okafor | an01 | review | 1 | 1 |" in text
    assert "| zz99 | zz99 | review | 1 | 0 |" in text
    assert "Per queue: auto_cleared 1, review 2." in text


def test_missing_unreadable_and_unexpected_reports(settings: Settings) -> None:
    _write_reports(settings.project_root, ["split_eval", "classify_eval"])
    reports_dir = settings.project_root / "reports"
    (reports_dir / "classify_cv.json").write_text("{not json", encoding="utf-8")
    (reports_dir / "extract_eval.json").write_text("[1, 2]", encoding="utf-8")
    (reports_dir / "split_ablation.json").write_text(
        json.dumps({"validation": {"rules": {}}}), encoding="utf-8"
    )

    reports = load_reports(reports_dir)
    assert reports["extract_eval_train"].note == "not run"
    assert reports["classify_cv"].note.startswith("unreadable: JSONDecodeError")
    assert reports["extract_eval"].note == "unreadable: not a JSON object"

    out, _, _ = write_results_summary(settings, now=NOW)
    text = out.read_text(encoding="utf-8")
    assert "_Unreadable: JSONDecodeError" in text
    assert "_Unreadable: not a JSON object._" in text
    assert "_Unexpected format (KeyError: 'overall')._" in text  # split_ablation lacks overall
    assert "| pairwise | 10 | 0.918 |" in text  # the other reports still render
    assert "| Classify (macro-F1) | unreadable | 0.990 |" in text
    assert "| Split (boundary F1, recommended method) | n/a | 0.918 |" in text


def test_extract_report_with_no_evaluated_document(settings: Settings) -> None:
    root = settings.project_root
    data = {
        **_extract("train", 0.0),
        "evaluated_documents": 0,
        "fields": {},
        "errors": [{"ticker": "ACME", "error": f"{root.as_posix()}/config/x.yaml has no 'row_labels'"}],
    }
    (root / "reports").mkdir(parents=True)
    (root / "reports" / "extract_eval_train.json").write_text(json.dumps(data), encoding="utf-8")
    text = write_results_summary(settings, now=NOW)[0].read_text(encoding="utf-8")
    assert "**No document was evaluated" in text
    assert "First error (ACME): config/x.yaml has no 'row_labels'" in text


def test_unreadable_database(settings: Settings) -> None:
    db_path = settings.paths.db_path
    db_path.parent.mkdir(parents=True)
    db_path.write_bytes(b"not a database")
    counts = read_pipeline_counts(db_path, "data/quorum.db")
    assert counts.note is not None and counts.note.startswith("database unreadable")
    assert counts.packets == {}


def test_limitations_from_markers(tmp_path: Path) -> None:
    decisions = tmp_path / "decisions.md"
    decisions.write_text(
        "# Decisions\n\n## Decisions\n"
        "- Plain decision with nothing to report.\n"
        "- Known limitations of the parser: it misses\n  wrapped lines. Recorded.\n"
        "- Footer number (footer_page_number): read from the lowest row. Forms vary. Known limit: a bare\n"
        "  number is read as a page. Other text.\n"
        "- Remaining misses (not fixed; see notes): AXP revenue.\n",
        encoding="utf-8",
    )
    assert load_limitations(decisions) == [
        "Known limitations of the parser: it misses wrapped lines. Recorded.",
        "Footer number (footer_page_number): Known limit: a bare number is read as a page.",
        "Remaining misses (not fixed; see notes): AXP revenue.",
    ]


def test_limitations_section_wins(tmp_path: Path) -> None:
    decisions = tmp_path / "decisions.md"
    decisions.write_text(
        "## Decisions\n- Known limit elsewhere.\n\n## Known limitations\n- First one\n  continued.\n- Second.\n"
        "\n## Later\n- Not this.\n",
        encoding="utf-8",
    )
    assert load_limitations(decisions) == ["First one continued.", "Second."]
    assert load_limitations(tmp_path / "missing.md") == []


def test_table_escapes_pipes_and_line_breaks() -> None:
    assert table(["a", "b"], [["x|y", "two\nlines"]]) == [
        "| a | b |",
        "| --- | --- |",
        "| x\\|y | two lines |",
    ]
    assert table(["a"], []) == ["| a |", "| --- |", "|  |"]


def test_cli_handler(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="quorum.cli")
    _write_reports(settings.project_root, ["split_eval"])
    out = settings.project_root / "elsewhere" / "summary.md"
    args = build_parser().parse_args(["results-summary", "--out", str(out)])
    assert args.handler(args, settings) == 0
    assert out.is_file()
    assert "split_eval.json: ok" in caplog.text
    assert "classify_cv.json: not run" in caplog.text
    assert "data/quorum.db: database not found" in caplog.text
    assert f"wrote {out}" in caplog.text
