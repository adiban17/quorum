"""Tests for quorum.pipeline.stages.split_packet and quorum.split.get_splitter (tmp_path only)."""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import Engine

from quorum.config import ConfigError, Settings, SplitSettings
from quorum.db.session import get_session
from quorum.db.status import EventStatus, PacketStatus
from quorum.paths import resolve_data_path
from quorum.pipeline import stages
from quorum.pipeline.stages import split_packet
from quorum.split import check_processed_dir, get_splitter
from quorum.split.llm import LlmSplitter
from quorum.split.pairwise import PairwiseSplitter
from quorum.split.rules import RulesSplitter
from split_support import add_packet, annual_filing, documents_of, events_of, packet_docs, packet_row


def rules_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"split": SplitSettings(method="rules")})


def test_split_packet_writes_documents_and_rows(sec_settings: Settings, db_engine: Engine) -> None:
    settings = rules_settings(sec_settings)
    pages, ranges = packet_docs(annual_filing("ACME"))
    packet_id = add_packet(db_engine, settings, pages)

    with get_session(db_engine) as session:
        outcome = split_packet(session, packet_id, settings)

    assert outcome.outcome == "split" and outcome.documents == 4 and outcome.method == "rules"
    docs = documents_of(db_engine, packet_id)
    assert [(d.doc_index, d.start_page, d.end_page) for d in docs] == [
        (i, s, e) for i, (s, e) in enumerate(ranges, start=1)
    ]
    assert [d.path for d in docs] == [f"processed/{packet_id}/{i}.pdf" for i in range(1, 5)]
    assert {d.split_method for d in docs} == {"rules"}
    for doc in docs:
        with pymupdf.open(resolve_data_path(doc.path, settings)) as pdf:
            assert pdf.page_count == doc.end_page - doc.start_page + 1

    packet = packet_row(db_engine, packet_id)
    assert packet.status == PacketStatus.SPLIT and packet.current_stage == "split" and packet.error is None
    events = events_of(db_engine, packet_id)
    assert [e.status for e in events] == [EventStatus.STARTED, EventStatus.OK]
    assert events[1].duration_ms is not None and events[1].message == "4 documents (rules)"
    assert {e.stage for e in events} == {"split"}
    assert not [p for p in settings.paths.processed_dir.iterdir() if p.name.startswith(".")]


def test_rerun_replaces_documents(sec_settings: Settings, db_engine: Engine) -> None:
    settings = rules_settings(sec_settings)
    pages, _ranges = packet_docs(annual_filing("ACME"))
    packet_id = add_packet(db_engine, settings, pages)
    with get_session(db_engine) as session:
        split_packet(session, packet_id, settings)

    class OneDocument:
        method = "one"

        def predict_starts(self, pages: list) -> list[int]:
            return [0]

    with get_session(db_engine) as session:
        outcome = split_packet(session, packet_id, settings, OneDocument())

    docs = documents_of(db_engine, packet_id)
    assert outcome.documents == 1
    assert [(d.doc_index, d.start_page, d.end_page, d.split_method) for d in docs] == [
        (1, 1, len(pages), "one")
    ]
    folder = settings.paths.processed_dir / str(packet_id)
    assert sorted(p.name for p in folder.iterdir()) == ["1.pdf"]  # stale 2.pdf..4.pdf are gone
    assert [e.status for e in events_of(db_engine, packet_id)].count(EventStatus.OK) == 2


def test_failure_marks_packet_failed(sec_settings: Settings, db_engine: Engine) -> None:
    settings = rules_settings(sec_settings)
    packet_id = add_packet(db_engine, settings, packet_docs(annual_filing("ACME"))[0])

    class Broken:
        method = "broken"

        def predict_starts(self, pages: list) -> list[int]:
            raise RuntimeError("model exploded")

    with get_session(db_engine) as session:
        outcome = split_packet(session, packet_id, settings, Broken())

    assert outcome.outcome == "failed"
    assert outcome.message == "split: RuntimeError: model exploded"
    packet = packet_row(db_engine, packet_id)
    assert packet.status == PacketStatus.FAILED and packet.error == outcome.message
    assert packet.current_stage == "split"
    events = events_of(db_engine, packet_id)
    assert [e.status for e in events] == [EventStatus.STARTED, EventStatus.FAILED]
    assert events[1].message == outcome.message and events[1].duration_ms is not None
    assert documents_of(db_engine, packet_id) == []
    assert not list(settings.paths.processed_dir.glob("*"))


def test_missing_pdf_marks_packet_failed(sec_settings: Settings, db_engine: Engine) -> None:
    settings = rules_settings(sec_settings)
    packet_id = add_packet(db_engine, settings, packet_docs(annual_filing("ACME"))[0])
    resolve_data_path(packet_row(db_engine, packet_id).path, settings).unlink()

    with get_session(db_engine) as session:
        outcome = split_packet(session, packet_id, settings)

    assert outcome.outcome == "failed"
    assert packet_row(db_engine, packet_id).status == PacketStatus.FAILED


def test_failed_rerun_keeps_old_documents(sec_settings: Settings, db_engine: Engine) -> None:
    settings = rules_settings(sec_settings)
    packet_id = add_packet(db_engine, settings, packet_docs(annual_filing("ACME"))[0])
    with get_session(db_engine) as session:
        split_packet(session, packet_id, settings)

    class Broken:
        method = "broken"

        def predict_starts(self, pages: list) -> list[int]:
            raise RuntimeError("nope")

    with get_session(db_engine) as session:
        split_packet(session, packet_id, settings, Broken())

    docs = documents_of(db_engine, packet_id)
    assert len(docs) == 4
    assert all(resolve_data_path(d.path, settings).is_file() for d in docs)


@pytest.mark.parametrize("status", [PacketStatus.FAILED, PacketStatus.CLASSIFIED])
def test_other_statuses_are_skipped(sec_settings: Settings, db_engine: Engine, status: PacketStatus) -> None:
    settings = rules_settings(sec_settings)
    packet_id = add_packet(db_engine, settings, packet_docs(annual_filing("ACME"))[0], status=status)

    with get_session(db_engine) as session:
        outcome = split_packet(session, packet_id, settings)
        missing = split_packet(session, 999, settings)

    assert outcome.outcome == "skipped" and status.value in (outcome.message or "")
    assert missing.outcome == "missing"
    assert events_of(db_engine, packet_id) == []
    assert packet_row(db_engine, packet_id).status == status


def test_processed_dir_must_be_inside_data_dir(
    sec_settings: Settings, db_engine: Engine, tmp_path: Path
) -> None:
    paths = sec_settings.paths.model_copy(update={"processed_dir": tmp_path / "elsewhere"})
    settings = sec_settings.model_copy(update={"paths": paths})
    with pytest.raises(ConfigError, match="processed_dir"):
        check_processed_dir(settings)
    with get_session(db_engine) as session, pytest.raises(ConfigError):
        split_packet(session, 1, settings)


def test_get_splitter(sec_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    assert isinstance(get_splitter(rules_settings(sec_settings)), RulesSplitter)
    llm = sec_settings.model_copy(update={"split": SplitSettings(method="llm")})
    assert isinstance(get_splitter(llm), LlmSplitter)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        splitter = get_splitter(sec_settings)  # default pairwise, no model file
    assert isinstance(splitter, RulesSplitter)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "train-splitter" in warnings[0].getMessage()


def test_get_splitter_unusable_model_falls_back(
    sec_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    path = sec_settings.paths.models_dir / "splitter.joblib"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"junk")
    with caplog.at_level(logging.WARNING):
        assert isinstance(get_splitter(sec_settings), RulesSplitter)
    assert "cannot read" in caplog.text


def test_pairwise_missing_falls_back_in_split_packet(
    sec_settings: Settings, db_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    packet_id = add_packet(db_engine, sec_settings, packet_docs(annual_filing("ACME"))[0])
    with caplog.at_level(logging.WARNING), get_session(db_engine) as session:
        outcome = split_packet(session, packet_id, sec_settings)
    assert outcome.outcome == "split" and outcome.method == "rules"
    assert {d.split_method for d in documents_of(db_engine, packet_id)} == {"rules"}
    assert "using the rules splitter" in caplog.text


def test_stage_uses_given_pairwise_splitter(sec_settings: Settings, db_engine: Engine) -> None:
    packet_id = add_packet(db_engine, sec_settings, packet_docs(annual_filing("ACME"))[0])

    class AlwaysNo:
        def predict_proba(self, x: object) -> object:
            import numpy as np

            return np.tile([1.0, 0.0], (len(x), 1))  # type: ignore[arg-type]

    class Identity:
        def transform(self, texts: list[str]) -> object:
            from scipy.sparse import csr_matrix

            return csr_matrix((len(texts), 1))

    splitter = PairwiseSplitter(Identity(), AlwaysNo(), threshold=0.5)
    with get_session(db_engine) as session:
        outcome = stages.split_packet(session, packet_id, sec_settings, splitter)
    assert outcome.method == "pairwise" and outcome.documents == 1
