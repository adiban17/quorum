"""Classify stage: write a document's type, confidence and review flag. Flushes and never commits."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy.orm import Session

from quorum.classify.doc_classifier import load_classifier, needs_review, read_document_text
from quorum.config import Settings
from quorum.db.models import Document
from quorum.paths import resolve_data_path

logger = logging.getLogger(__name__)

OUTCOME_OK, OUTCOME_FAILED, OUTCOME_NO_TEXT, OUTCOME_MISSING = "ok", "failed", "no_text", "missing"
CONF_DECIMALS = 3


class Classifier(Protocol):
    def predict(self, text: str) -> tuple[str, float]: ...


@dataclass(frozen=True)
class ClassifyOutcome:
    document_id: int
    outcome: str  # ok | failed | no_text | missing
    doc_type: str | None = None
    confidence: float | None = None
    needs_review: bool = False
    message: str | None = None


def classify_document(
    session: Session, document_id: int, settings: Settings, classifier: Classifier | None = None
) -> ClassifyOutcome:
    """Classify one document from the page text of its PDF (first 2 pages and the last).

    ok: doc_type, doc_type_conf and needs_review (confidence < classify.review_confidence) are written. An
    unreadable PDF (failed) or one with no text on those pages (no_text) gets doc_type NULL and needs_review.
    An unknown id writes nothing. Loads the saved model when no classifier is given (FileNotFoundError /
    ClassifierModelError propagate)."""
    document = session.get(Document, document_id)
    if document is None:
        logger.warning("classify: document %s not found", document_id)
        return ClassifyOutcome(document_id, OUTCOME_MISSING, message="document not found")
    classifier = classifier or load_classifier(settings)
    packet_id = document.packet_id

    try:
        text = read_document_text(resolve_data_path(document.path, settings))
    except Exception as exc:  # noqa: BLE001 - an unreadable document goes to review, never crashes the run
        message = f"classify: {type(exc).__name__}: {exc}"
        logger.warning("classify: packet %s document %s FAILED: %s", packet_id, document_id, message)
        _write(document, None, None, True)
        session.flush()
        return ClassifyOutcome(document_id, OUTCOME_FAILED, needs_review=True, message=message)

    if not text.strip():
        logger.warning("classify: packet %s document %s has no text; needs review", packet_id, document_id)
        _write(document, None, 0.0, True)
        session.flush()
        return ClassifyOutcome(
            document_id, OUTCOME_NO_TEXT, confidence=0.0, needs_review=True, message="no text"
        )

    doc_type, confidence = classifier.predict(text)
    confidence = round(confidence, CONF_DECIMALS)
    review = needs_review(confidence, settings.classify.review_confidence)
    _write(document, doc_type, confidence, review)
    session.flush()
    logger.info(
        "classify: packet %s document %s -> %s (%.3f%s)",
        packet_id,
        document_id,
        doc_type,
        confidence,
        ", needs review" if review else "",
    )
    return ClassifyOutcome(document_id, OUTCOME_OK, doc_type, confidence, review)


def _write(document: Document, doc_type: str | None, confidence: float | None, review: bool) -> None:
    document.doc_type = doc_type
    document.doc_type_conf = confidence
    document.needs_review = review
