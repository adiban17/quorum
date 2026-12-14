"""Tests for quorum.classify.stage.classify_document (stub classifier, real document PDFs under tmp_path)."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine

from quorum.classify import stage
from quorum.classify.stage import classify_document
from quorum.config import Settings
from quorum.db.models import Document
from quorum.db.session import get_session
from quorum.paths import to_data_rel
from split_support import PageSpec, add_packet, blank, cover, write_pdf


class Stub:
    def __init__(self, label: str, confidence: float) -> None:
        self.label, self.confidence = label, confidence
        self.texts: list[str] = []

    def predict(self, text: str) -> tuple[str, float]:
        self.texts.append(text)
        return self.label, self.confidence


def add_document(engine: Engine, settings: Settings, pages: list[PageSpec] | None, raw: bytes = b"") -> int:
    """A packet with one document whose PDF has these pages (or these raw bytes when pages is None)."""
    packet_id = add_packet(engine, settings, [cover("ACME")])
    path = settings.paths.processed_dir / str(packet_id) / "1.pdf"
    if pages is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    else:
        write_pdf(path, pages)
    with get_session(engine) as session:
        doc = Document(
            packet_id=packet_id,
            doc_index=1,
            start_page=1,
            end_page=max(len(pages or []), 1),
            path=to_data_rel(path, settings),
            split_method="rules",
        )
        session.add(doc)
        session.flush()
        return doc.id


def only_document(engine: Engine) -> Document:
    with get_session(engine) as session:
        return session.query(Document).one()


def run(engine: Engine, settings: Settings, document_id: int, classifier: Stub) -> stage.ClassifyOutcome:
    with get_session(engine) as session:
        return classify_document(session, document_id, settings, classifier)


def test_writes_type_confidence_and_flag(sec_settings: Settings, db_engine: Engine) -> None:
    doc_id = add_document(db_engine, sec_settings, [cover("ACME", "10-Q"), [("BODY", 9.0)], [("END", 9.0)]])
    stub = Stub("10-Q", 0.91234)

    outcome = run(db_engine, sec_settings, doc_id, stub)

    assert outcome.outcome == "ok" and outcome.doc_type == "10-Q" and outcome.confidence == 0.912
    assert not outcome.needs_review
    doc = only_document(db_engine)
    assert (doc.doc_type, doc.doc_type_conf, doc.needs_review) == ("10-Q", 0.912, False)
    assert "FORM 10-Q" in stub.texts[0] and "END" in stub.texts[0]


def test_low_confidence_needs_review_and_rerun_clears_it(sec_settings: Settings, db_engine: Engine) -> None:
    doc_id = add_document(db_engine, sec_settings, [cover("ACME")])

    outcome = run(db_engine, sec_settings, doc_id, Stub("EX-99", 0.59))
    assert outcome.needs_review
    assert only_document(db_engine).needs_review is True

    outcome = run(db_engine, sec_settings, doc_id, Stub("10-K", 0.6))
    assert not outcome.needs_review
    doc = only_document(db_engine)
    assert (doc.doc_type, doc.needs_review) == ("10-K", False)


def test_review_threshold_comes_from_settings(sec_settings: Settings, db_engine: Engine) -> None:
    settings = sec_settings.model_copy(
        update={"classify": sec_settings.classify.model_copy(update={"review_confidence": 0.95})}
    )
    doc_id = add_document(db_engine, settings, [cover("ACME")])
    assert run(db_engine, settings, doc_id, Stub("10-K", 0.9)).needs_review


def test_unreadable_pdf_fails_into_review(
    sec_settings: Settings, db_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    doc_id = add_document(db_engine, sec_settings, None, raw=b"not a pdf")
    stub = Stub("10-K", 0.99)

    outcome = run(db_engine, sec_settings, doc_id, stub)

    assert outcome.outcome == "failed" and outcome.needs_review and stub.texts == []
    doc = only_document(db_engine)
    assert (doc.doc_type, doc.doc_type_conf, doc.needs_review) == (None, None, True)
    assert "FAILED" in caplog.text and "packet" in caplog.text


def test_blank_document_has_no_text(sec_settings: Settings, db_engine: Engine) -> None:
    doc_id = add_document(db_engine, sec_settings, [blank(), blank()])

    outcome = run(db_engine, sec_settings, doc_id, Stub("10-K", 0.99))

    assert outcome.outcome == "no_text" and outcome.needs_review
    doc = only_document(db_engine)
    assert (doc.doc_type, doc.doc_type_conf, doc.needs_review) == (None, 0.0, True)


def test_unknown_document_is_missing(sec_settings: Settings, db_engine: Engine) -> None:
    outcome = run(db_engine, sec_settings, 999, Stub("10-K", 0.99))
    assert outcome.outcome == "missing"


def test_missing_model_raises(sec_settings: Settings, db_engine: Engine) -> None:
    doc_id = add_document(db_engine, sec_settings, [cover("ACME")])
    with get_session(db_engine) as session, pytest.raises(FileNotFoundError):
        classify_document(session, doc_id, sec_settings)
