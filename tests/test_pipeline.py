"""Tests for quorum.pipeline.orchestrator / worker / reset and the pipeline CLI (synthetic data under tmp_path)."""

from __future__ import annotations

import argparse
import inspect
import logging
import shutil
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import select

from demo_support import app_import
from pipeline_support import (
    CORRUPT_PDF,
    TENQ_ACCESSION,
    KeywordClassifier,
    Project,
    add_tenq,
    events,
    make_project,
    packets,
    stage_events,
    stub_models,
    table_counts,
)
from quorum import cli, cli_pipeline
from quorum.config import ConfigError
from quorum.db.models import Assignment, Company, Document, Extraction, SecFiling, XbrlFact
from quorum.db.session import get_session
from quorum.db.status import EntityStatus, EventStatus, ExtractionMethod, FilingStatus, PacketStatus, Queue
from quorum.ingest.run import run_ingest
from quorum.ingest.sources import EmlFolderSource
from quorum.paths import resolve_data_path
from quorum.pipeline import orchestrator, worker
from quorum.pipeline.orchestrator import (
    RESUME_FROM,
    STATUS_BEFORE,
    ReprocessError,
    process_pending,
    reprocess,
    start_stage,
)
from quorum.pipeline.reset import PIPELINE_TABLES, reset_pipeline
from quorum.pipeline.worker import run_round, run_worker
from quorum.reconcile.entity import clear_name_cache
from quorum.reconcile.stage import latest_extractions

ALL_STAGES = [("split", "ok"), ("classify", "ok"), ("extract", "ok"), ("reconcile", "ok"), ("route", "ok")]


@pytest.fixture(autouse=True)
def _fresh_name_cache():
    clear_name_cache()
    yield
    clear_name_cache()


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return make_project(tmp_path)


def _documents(project: Project, packet_id: int) -> list[Document]:
    with get_session(project.engine) as session:
        return list(
            session.scalars(select(Document).where(Document.packet_id == packet_id).order_by(Document.doc_index))
        )


def _assignments(project: Project, document_id: int) -> list[Assignment]:
    with get_session(project.engine) as session:
        return list(session.scalars(select(Assignment).where(Assignment.document_id == document_id)))


def _statuses(project: Project) -> list[tuple[PacketStatus, str | None]]:
    return [(p.status, p.current_stage) for p in packets(project.engine)]


def _ingest_only(project: Project) -> None:
    run_ingest(project.settings, EmlFolderSource(project.settings), project.engine)


# --------------------------------------------------------------------------- stage order


def test_resume_and_reset_statuses() -> None:
    assert start_stage(PacketStatus.RECEIVED) == "split"
    assert start_stage(PacketStatus.SPLIT) == "classify"
    assert start_stage(PacketStatus.CLASSIFIED) == "extract"
    assert start_stage(PacketStatus.EXTRACTED) == "reconcile"
    assert start_stage(PacketStatus.RECONCILED) == "route"
    assert start_stage(PacketStatus.ROUTED) is None
    assert start_stage(PacketStatus.FAILED) is None
    assert {stage: RESUME_FROM[status] for stage, status in STATUS_BEFORE.items()} == {s: s for s in STATUS_BEFORE}


# --------------------------------------------------------------------------- end to end


def test_round_end_to_end(project: Project) -> None:
    result = run_round(project.settings, project.engine, "eml", stub_models())

    assert result.ok
    assert result.ingest is not None and result.ingest.packets_received == 3
    assert [o.status for o in result.outcomes] == [PacketStatus.ROUTED] * 3
    assert _statuses(project) == [(PacketStatus.ROUTED, "route")] * 3
    for packet in packets(project.engine):
        assert stage_events(project.engine, packet.id) == ALL_STAGES
        assert all(e.duration_ms is not None for e in events(project.engine, packet.id) if e.status == EventStatus.OK)

    # The 10-K alone: verified against Acme's XBRL facts, auto-cleared to a Technology analyst.
    [tenk] = _documents(project, 1)
    assert (tenk.doc_type, tenk.start_page, tenk.end_page) == ("10-K", 1, 9)
    with get_session(project.engine) as session:
        recon = session.get(Document, tenk.id).reconciliation
        assert recon.filing_status == FilingStatus.VERIFIED
    [assignment] = _assignments(project, tenk.id)
    assert assignment.queue == Queue.AUTO_CLEARED and assignment.analyst_id in {"an01", "an02"}

    # 10-K + certification: two documents, the exhibit gets no reconciliation and no assignment.
    tenk2, cert = _documents(project, 2)
    assert (tenk2.doc_type, cert.doc_type, cert.start_page) == ("10-K", "EX-31", 10)
    assert _assignments(project, cert.id) == []

    # The 8-K: no company name, so UNMATCHED and reviewed by the General analyst.
    [eight_k] = _documents(project, 3)
    [review] = _assignments(project, eight_k.id)
    assert (review.queue, review.analyst_id) == (Queue.REVIEW, "an11") and review.reviewer_id is not None

    heartbeats = events(project.engine, status=EventStatus.HEARTBEAT)
    assert len(heartbeats) == 1 and heartbeats[0].packet_id is None and "3 ok" in heartbeats[0].message
    assert (project.settings.project_root / "reports" / "extractions.xlsx").is_file()
    outbox = project.settings.paths.eml_outbox_dir
    assert list(outbox.glob("*.eml")) == [] and len(list((outbox / "done").glob("*.eml"))) == 3


def test_10q_packet_reconciles_with_the_entity_matched(project: Project) -> None:
    add_tenq(project)
    result = run_round(project.settings, project.engine, "eml", stub_models())

    assert result.ok and [o.status for o in result.outcomes] == [PacketStatus.ROUTED] * 4
    [tenq] = _documents(project, 4)
    assert (tenq.doc_type, tenq.start_page, tenq.end_page) == ("10-Q", 1, 2)
    extract_events = [e for e in events(project.engine, 4) if e.stage == "extract"]
    assert [e.message for e in extract_events] == ["1 10-Q/8-K cover: 3/3 fields"]
    with get_session(project.engine) as session:
        latest = latest_extractions(session, tenq.id)
        assert set(latest) == {"company_name", "form_type", "period_end"}  # cover only, no figures
        assert (latest["company_name"].raw_text, latest["period_end"].raw_text) == ("ACME CORPORATION", "2024-06-29")
        recon = session.get(Document, tenq.id).reconciliation
        assert recon.entity_status == EntityStatus.MATCHED  # was UNMATCHED: no company_name for a 10-Q
        assert recon.filing_status == FilingStatus.NOT_APPLICABLE and recon.field_checks == []
        assert recon.matched_accession == TENQ_ACCESSION
    [assignment] = _assignments(project, tenq.id)
    assert assignment.queue == Queue.AUTO_CLEARED and assignment.analyst_id in {"an01", "an02"}


def test_corrupt_pdf_at_ingest_fails_and_others_finish(tmp_path: Path) -> None:
    project = make_project(tmp_path, corrupt=True)
    result = run_round(project.settings, project.engine, "eml", stub_models())

    statuses = _statuses(project)
    assert statuses[:3] == [(PacketStatus.ROUTED, "route")] * 3
    assert statuses[3] == (PacketStatus.FAILED, "ingest")
    assert result.ok  # a FAILED packet from ingest is recorded data, not a failure of this round
    assert [o.packet_id for o in result.outcomes] == [1, 2, 3]  # final packets are never processed


def test_corrupt_file_after_ingest_fails_at_split(project: Project) -> None:
    _ingest_only(project)
    second = packets(project.engine)[1]
    resolve_data_path(second.path, project.settings).write_bytes(CORRUPT_PDF)

    outcomes = process_pending(project.settings, project.engine, stub_models())

    assert [o.status for o in outcomes] == [PacketStatus.ROUTED, PacketStatus.FAILED, PacketStatus.ROUTED]
    failed = packets(project.engine)[1]
    assert (failed.status, failed.current_stage) == (PacketStatus.FAILED, "split")
    assert failed.error.startswith("split: ")
    assert stage_events(project.engine, failed.id) == [("split", "failed")]
    assert _documents(project, failed.id) == []


def test_stage_exception_rolls_back_that_stage(project: Project, caplog: pytest.LogCaptureFixture) -> None:
    classifier = KeywordClassifier(fail_on="CERTIFICATION")  # packet 2's second document
    with caplog.at_level(logging.ERROR, logger="quorum.pipeline.orchestrator"):
        result = run_round(project.settings, project.engine, "eml", stub_models(classifier))

    assert not result.ok
    assert [o.status for o in result.outcomes] == [PacketStatus.ROUTED, PacketStatus.FAILED, PacketStatus.ROUTED]
    failed = packets(project.engine)[1]
    assert (failed.status, failed.current_stage) == (PacketStatus.FAILED, "classify")
    assert failed.error.startswith("classify: RuntimeError: stub classifier refuses")
    assert stage_events(project.engine, failed.id) == [("split", "ok"), ("classify", "failed")]
    # split stayed committed; classify was rolled back whole, including the first document's type.
    docs = _documents(project, failed.id)
    assert len(docs) == 2 and [d.doc_type for d in docs] == [None, None]
    [record] = [r for r in caplog.records if "stage classify failed" in r.getMessage()]
    assert "packet_id=2" in record.getMessage() and record.exc_info is not None


def test_killed_mid_packet_resumes_at_the_next_stage(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = make_project(tmp_path / "clean")
    run_round(clean.settings, clean.engine, "eml", stub_models())

    def killed(*args: object) -> str:
        raise KeyboardInterrupt

    stages = orchestrator.STAGES
    monkeypatch.setattr(orchestrator, "STAGES", tuple(replace(s, run=killed) if s.name == "extract" else s for s in stages))
    with pytest.raises(KeyboardInterrupt):
        run_round(project.settings, project.engine, "eml", stub_models())
    first = packets(project.engine)[0]
    assert (first.status, first.current_stage) == (PacketStatus.CLASSIFIED, "classify")
    with get_session(project.engine) as session:
        assert session.scalar(select(Extraction.id)) is None  # nothing from the interrupted extract

    monkeypatch.setattr(orchestrator, "STAGES", stages)
    models = stub_models()
    result = run_round(project.settings, project.engine, "eml", models)

    assert result.outcomes[0].stages == ("extract", "reconcile", "route")
    assert stage_events(project.engine, first.id) == ALL_STAGES  # split and classify ran once
    assert _statuses(project) == [(PacketStatus.ROUTED, "route")] * 3
    assert table_counts(project.engine) == table_counts(clean.engine)


def test_two_rounds_create_no_duplicates(project: Project) -> None:
    run_round(project.settings, project.engine, "eml", stub_models())
    after_first = table_counts(project.engine)
    outbox = project.settings.paths.eml_outbox_dir
    for path in (outbox / "done").glob("*.eml"):
        shutil.copy(path, outbox / path.name)  # the same emails arrive again

    second = run_round(project.settings, project.engine, "eml", stub_models())

    assert second.ingest is not None and second.ingest.emails_duplicate == 3 and second.outcomes == []
    assert table_counts(project.engine) == after_first
    assert len(events(project.engine, status=EventStatus.HEARTBEAT)) == 2

    for _ in range(2):
        outcome = reprocess(project.settings, project.engine, 2, "split", stub_models())
        assert outcome.status == PacketStatus.ROUTED
    assert table_counts(project.engine) == after_first


def test_reprocess_from_extract_reruns_only_the_tail(project: Project) -> None:
    run_round(project.settings, project.engine, "eml", stub_models())
    [tenk] = _documents(project, 1)
    with get_session(project.engine) as session:
        session.add(
            Extraction(document_id=tenk.id, field="revenue", raw_text="400,000", value=400_000e6,
                       multiplier=1.0, method=ExtractionMethod.HUMAN, confidence=1.0)
        )
    before = events(project.engine, 1)
    models = stub_models()

    outcome = reprocess(project.settings, project.engine, 1, "extract", models)

    assert outcome.status == PacketStatus.ROUTED and outcome.stages == ("extract", "reconcile", "route")
    added = [(e.stage, e.status.value) for e in events(project.engine, 1)[len(before):]]
    assert added == [("extract", "ok"), ("reconcile", "ok"), ("route", "ok")]
    assert models.classifier.calls == 0 and models.splitter.calls == 0
    assert [d.id for d in _documents(project, 1)] == [tenk.id]
    with get_session(project.engine) as session:
        latest = latest_extractions(session, tenk.id)
        assert latest["revenue"].method == ExtractionMethod.HUMAN  # the correction survives and wins
        assert session.get(Document, tenk.id).reconciliation.filing_status == FilingStatus.MISMATCH
    assert len(_assignments(project, tenk.id)) == 1


def test_reprocess_refusals(tmp_path: Path) -> None:
    project = make_project(tmp_path, corrupt=True)
    run_round(project.settings, project.engine, "eml", stub_models())
    with pytest.raises(LookupError):
        reprocess(project.settings, project.engine, 99, "split", stub_models())
    with pytest.raises(ReprocessError, match="no documents"):
        reprocess(project.settings, project.engine, 4, "classify", stub_models())  # failed at ingest
    with pytest.raises(ReprocessError, match="unknown stage"):
        reprocess(project.settings, project.engine, 1, "ingest", stub_models())
    assert packets(project.engine)[3].status == PacketStatus.FAILED  # refusals change nothing


def test_missing_classifier_is_a_config_error_and_touches_no_packet(project: Project) -> None:
    _ingest_only(project)
    with pytest.raises(ConfigError, match="train-classifier"):
        process_pending(project.settings, project.engine)  # no model file under tmp_path
    assert _statuses(project) == [(PacketStatus.RECEIVED, None)] * 3


# --------------------------------------------------------------------------- worker loop


def test_worker_stop_finishes_the_current_packet(project: Project) -> None:
    stop = threading.Event()
    classifier = KeywordClassifier()
    classifier.on_call.append(stop.set)  # Ctrl+C arrives while packet 1 is being classified

    rounds = run_worker(project.settings, project.engine, "eml", interval=60, models=stub_models(classifier), stop=stop)

    assert len(rounds) == 1
    assert _statuses(project) == [(PacketStatus.ROUTED, "route"), (PacketStatus.RECEIVED, None), (PacketStatus.RECEIVED, None)]
    assert len(events(project.engine, status=EventStatus.HEARTBEAT)) == 1


def test_run_once_matches_the_control_page(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline_component = app_import("components.pipeline")
    run_once = pipeline_component.find_run_once()
    assert run_once is orchestrator.run_once
    assert all(p.default is not inspect.Parameter.empty for p in inspect.signature(run_once).parameters.values())

    def no_default_engine() -> None:
        raise AssertionError("the Control page passes its own engine")

    monkeypatch.setattr(worker, "get_settings", lambda: project.settings)
    monkeypatch.setattr(worker, "get_engine", no_default_engine)
    monkeypatch.setattr(orchestrator, "load_models", lambda settings: stub_models())
    outcome = run_once(engine=project.engine)  # exactly how the Control page calls it

    assert str(outcome).startswith("eml: 3 new emails (3 packets); 3 packets processed, 3 ok, 0 failed")
    assert _statuses(project) == [(PacketStatus.ROUTED, "route")] * 3


# --------------------------------------------------------------------------- reset-demo


def test_reset_pipeline_keeps_reference_data(project: Project) -> None:
    run_round(project.settings, project.engine, "eml", stub_models())
    kept = {name: table_counts(project.engine)[name] for name in ("companies", "sec_filings", "xbrl_facts")}
    assert all(kept.values())

    result = reset_pipeline(project.settings, project.engine)

    counts = table_counts(project.engine, skip=())
    assert all(counts[model.__tablename__] == 0 for model in PIPELINE_TABLES)
    assert {name: counts[name] for name in kept} == kept
    assert result.rows["packets"] == 3 and result.rows["pipeline_events"] > 0
    assert result.files["inbox_dir"] > 0 and result.files["processed_dir"] > 0
    for folder in (project.settings.paths.inbox_dir, project.settings.paths.processed_dir):
        assert folder.is_dir() and list(folder.iterdir()) == []
    with get_session(project.engine) as session:
        assert session.scalar(select(Company.cik)) and session.scalar(select(SecFiling.accession))
        assert session.scalar(select(XbrlFact.id))


def test_reset_refuses_a_working_dir_outside_data(project: Project) -> None:
    paths = project.settings.paths.model_copy(update={"processed_dir": project.settings.project_root / "elsewhere"})
    with pytest.raises(ConfigError, match="processed_dir"):
        reset_pipeline(project.settings.model_copy(update={"paths": paths}), project.engine)


# --------------------------------------------------------------------------- CLI


@pytest.fixture
def cli_project(project: Project, monkeypatch: pytest.MonkeyPatch) -> Project:
    monkeypatch.setattr(cli, "get_settings", lambda: project.settings)
    monkeypatch.setattr(cli_pipeline, "get_engine", lambda: project.engine)
    monkeypatch.setattr(orchestrator, "load_models", lambda settings: stub_models())
    return project


def test_cli_run_once_worker_once_and_reprocess(cli_project: Project) -> None:
    assert cli.main(["run-once", "--source", "eml"]) == 0
    assert _statuses(cli_project) == [(PacketStatus.ROUTED, "route")] * 3
    assert cli.main(["worker", "--source", "eml", "--interval", "1", "--once"]) == 0
    assert len(events(cli_project.engine, status=EventStatus.HEARTBEAT)) == 2

    assert cli.main(["reprocess", "--packet", "1", "--from-stage", "reconcile"]) == 0
    assert cli.main(["reprocess", "--packet", "42", "--from-stage", "split"]) == 1
    with pytest.raises(SystemExit):
        cli.main(["reprocess", "--packet", "1", "--from-stage", "ingest"])


def test_cli_run_once_exits_1_when_a_packet_fails(cli_project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orchestrator, "load_models", lambda settings: stub_models(KeywordClassifier(fail_on="FORM 8-K")))
    assert cli.main(["run-once", "--source", "eml"]) == 1
    assert packets(cli_project.engine)[2].status == PacketStatus.FAILED
    assert cli.main(["reprocess", "--packet", "3", "--from-stage", "classify"]) == 1  # still fails


def test_cli_run_once_without_a_model_exits_2(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: project.settings)
    monkeypatch.setattr(cli_pipeline, "get_engine", lambda: project.engine)
    assert cli.main(["run-once", "--source", "eml"]) == 2


def test_cli_reset_demo_asks_first(cli_project: Project) -> None:
    run_round(cli_project.settings, cli_project.engine, "eml", stub_models())
    before = table_counts(cli_project.engine)
    args = argparse.Namespace(yes=False)

    assert cli_pipeline._cmd_reset_demo(args, cli_project.settings, ask=lambda prompt: "no") == 1
    assert table_counts(cli_project.engine) == before

    def eof(prompt: str) -> str:
        raise EOFError

    assert cli_pipeline._cmd_reset_demo(args, cli_project.settings, ask=eof) == 1
    assert cli_pipeline._cmd_reset_demo(args, cli_project.settings, ask=lambda prompt: "yes") == 0
    assert table_counts(cli_project.engine)["packets"] == 0
    assert cli.main(["reset-demo", "--yes"]) == 0
