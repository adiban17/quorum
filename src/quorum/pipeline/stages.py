"""Individual pipeline stages. Each takes a Session, flushes and never commits; the orchestrator commits.

split_packet is the split stage itself. The packet-level wrappers below (classify_packet, extract_packet,
reconcile_packet, route_packet) run an existing document stage over every document of a packet and return the
message for the stage's pipeline event; they raise on any error. Each document stage already deletes its own
earlier output, so a wrapper can always be re-run.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from quorum.classify.doc_classifier import ClassifierModelError, load_classifier
from quorum.classify.stage import Classifier, classify_document
from quorum.config import ConfigError, Settings
from quorum.db.models import Assignment, Document, Packet, PipelineEvent
from quorum.db.status import EventStatus, PacketStatus, Queue
from quorum.extract.llm import JsonLlm
from quorum.extract.stage import extract_document
from quorum.llm.provider import get_provider
from quorum.paths import resolve_data_path, to_data_rel
from quorum.pdfutils.pages import extract_page_features
from quorum.reconcile.stage import reconcile_document
from quorum.route.assign import route_document
from quorum.split import check_processed_dir, get_splitter
from quorum.split.base import Range, Splitter, starts_to_ranges, write_documents

logger = logging.getLogger(__name__)

STAGE_SPLIT = "split"
STAGE_CLASSIFY = "classify"
STAGE_EXTRACT = "extract"
STAGE_RECONCILE = "reconcile"
STAGE_ROUTE = "route"
SPLITTABLE = (PacketStatus.RECEIVED, PacketStatus.SPLIT)

OUTCOME_SPLIT, OUTCOME_FAILED, OUTCOME_SKIPPED, OUTCOME_MISSING = "split", "failed", "skipped", "missing"


@dataclass(frozen=True)
class SplitOutcome:
    packet_id: int
    outcome: str  # split | failed | skipped | missing
    documents: int = 0
    method: str | None = None
    message: str | None = None


def _event(
    session: Session, packet_id: int, status: EventStatus, message: str | None, ms: int | None
) -> None:
    session.add(
        PipelineEvent(packet_id=packet_id, stage=STAGE_SPLIT, status=status, message=message, duration_ms=ms)
    )


def _replace_dir(staging: Path, final: Path) -> None:
    """Move staging to final; an existing final folder is moved aside first and removed afterwards."""
    old: Path | None = None
    if final.exists():
        old = final.with_name(f".{final.name}-old-{staging.name}")
        final.rename(old)
    staging.rename(final)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def split_packet(
    session: Session, packet_id: int, settings: Settings, splitter: Splitter | None = None
) -> SplitOutcome:
    """Split one RECEIVED (or already SPLIT, to re-run) packet into document PDFs and Document rows.

    Documents go to processed_dir/<packet_id>/<doc_index>.pdf (doc_index 1-based). A failure while reading,
    predicting or writing marks the packet FAILED with a FAILED event and returns; old documents stay as they
    were. Raises ConfigError if processed_dir is outside data_dir. Database errors propagate.
    """
    check_processed_dir(settings)
    packet = session.get(Packet, packet_id)
    if packet is None:
        logger.warning("split: packet %s not found", packet_id)
        return SplitOutcome(packet_id, OUTCOME_MISSING, message="packet not found")
    if packet.status not in SPLITTABLE:
        message = f"status is {packet.status.value}, not RECEIVED or SPLIT"
        logger.warning("split: packet %s skipped: %s", packet_id, message)
        return SplitOutcome(packet_id, OUTCOME_SKIPPED, message=message)

    splitter = splitter or get_splitter(settings)
    began = time.perf_counter()
    _event(session, packet_id, EventStatus.STARTED, None, None)
    session.flush()

    processed_dir = settings.paths.processed_dir
    staging: Path | None = None
    try:
        source = resolve_data_path(packet.path, settings)
        pages = extract_page_features(source)
        if not pages:
            raise ValueError("PDF has no pages")
        ranges: list[Range] = starts_to_ranges(splitter.predict_starts(pages), len(pages))
        processed_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=processed_dir, prefix=f".{packet_id}-"))
        write_documents(source, ranges, staging)
    except Exception as exc:  # noqa: BLE001 - any packet problem becomes a FAILED packet, never a crash
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        ms = round((time.perf_counter() - began) * 1000)
        error = f"{STAGE_SPLIT}: {type(exc).__name__}: {exc}"
        logger.warning("split: packet %s FAILED: %s", packet_id, error)
        packet.status = PacketStatus.FAILED
        packet.current_stage = STAGE_SPLIT
        packet.error = error
        _event(session, packet_id, EventStatus.FAILED, error, ms)
        session.flush()
        return SplitOutcome(packet_id, OUTCOME_FAILED, method=splitter.method, message=error)

    session.execute(delete(Document).where(Document.packet_id == packet_id))
    session.expire(packet, ["documents"])
    final = processed_dir / str(packet_id)
    _replace_dir(staging, final)
    for doc_index, (start, end) in enumerate(ranges, start=1):
        session.add(
            Document(
                packet_id=packet_id,
                doc_index=doc_index,
                start_page=start + 1,
                end_page=end + 1,
                path=to_data_rel(final / f"{doc_index}.pdf", settings),
                split_method=splitter.method,
            )
        )
    packet.status = PacketStatus.SPLIT
    packet.current_stage = STAGE_SPLIT
    packet.error = None
    ms = round((time.perf_counter() - began) * 1000)
    message = f"{len(ranges)} documents ({splitter.method})"
    _event(session, packet_id, EventStatus.OK, message, ms)
    session.flush()
    logger.info("split: packet %s -> %s in %d ms", packet_id, message, ms)
    return SplitOutcome(packet_id, OUTCOME_SPLIT, documents=len(ranges), method=splitter.method)


# --------------------------------------------------------------------------- packet-level stages


@dataclass(frozen=True)
class PipelineModels:
    """What the stages need, loaded once per run: the splitter, the document classifier and the LLM (or None)."""

    splitter: Splitter
    classifier: Classifier
    provider: JsonLlm | None = None


def load_models(settings: Settings) -> PipelineModels:
    """get_splitter (rules with a WARNING when the model is missing), the saved classifier and get_provider.

    A missing or unusable classifier raises ConfigError, so it stops the run instead of failing every packet."""
    try:
        classifier = load_classifier(settings)
    except (FileNotFoundError, ClassifierModelError) as exc:
        raise ConfigError(f"document classifier unusable: {exc} (run train-classifier)") from exc
    return PipelineModels(get_splitter(settings), classifier, get_provider(settings))


class StageRecorded(RuntimeError):
    """The stage already marked the packet FAILED and wrote its FAILED event (split_packet); commit as it is."""


def _document_ids(session: Session, packet_id: int) -> list[int]:
    return list(
        session.scalars(
            select(Document.id).where(Document.packet_id == packet_id).order_by(Document.doc_index, Document.id)
        )
    )


def split_stage(session: Session, packet: Packet, settings: Settings, models: PipelineModels) -> str:
    """split_packet; a failed split (already recorded by split_packet) raises StageRecorded."""
    outcome = split_packet(session, packet.id, settings, models.splitter)
    if outcome.outcome == OUTCOME_FAILED:
        raise StageRecorded(outcome.message or "split failed")
    if outcome.outcome != OUTCOME_SPLIT:
        raise RuntimeError(f"split {outcome.outcome}: {outcome.message}")
    return f"{outcome.documents} documents ({outcome.method})"


def classify_packet(session: Session, packet: Packet, settings: Settings, models: PipelineModels) -> str:
    """classify_document on every document of the packet."""
    ids = _document_ids(session, packet.id)
    types: list[str] = []
    review = 0
    for document_id in ids:
        outcome = classify_document(session, document_id, settings, models.classifier)
        types.append(outcome.doc_type or "?")
        review += int(outcome.needs_review)
    message = f"{len(ids)} documents: {', '.join(types) or 'none'}"
    return message + (f" ({review} need review)" if review else "")


def extract_packet(session: Session, packet: Packet, settings: Settings, models: PipelineModels) -> str:
    """extract_document on every document: 10-Ks are extracted in full, 10-Q / 8-K covers only, the others only
    lose stale machine rows."""
    full: list[str] = []
    covers: list[str] = []
    for document_id in _document_ids(session, packet.id):
        result = extract_document(session, document_id, settings, models.provider)
        if result is not None:
            (covers if result.cover_only else full).append(f"{len(result.found())}/{len(result.field_names())}")
    parts = []
    if full:
        parts.append(f"{len(full)} 10-K: " + ", ".join(f"{part} fields" for part in full))
    if covers:
        parts.append(f"{len(covers)} 10-Q/8-K cover: " + ", ".join(f"{part} fields" for part in covers))
    return "; ".join(parts) or "no 10-K, 10-Q or 8-K documents"


def reconcile_packet(session: Session, packet: Packet, settings: Settings, models: PipelineModels) -> str:
    """reconcile_document on every document (10-K full; 10-Q / 8-K entity only; others get no reconciliation)."""
    statuses: Counter[str] = Counter()
    skipped = 0
    for document_id in _document_ids(session, packet.id):
        reconciliation = reconcile_document(session, document_id, settings)
        if reconciliation is None:
            skipped += 1
        else:
            statuses[str(reconciliation.filing_status)] += 1
    parts = [f"{count} {status}" for status, count in sorted(statuses.items())]
    if skipped:
        parts.append(f"{skipped} not reconciled")
    return ", ".join(parts) or "no documents"


def route_packet(session: Session, packet: Packet, settings: Settings, models: PipelineModels) -> str:
    """Delete the packet's undecided assignments, then route_document on every document."""
    ids = _document_ids(session, packet.id)
    if ids:
        session.execute(
            delete(Assignment).where(Assignment.document_id.in_(ids), Assignment.decision.is_(None))
        )
        session.expire_all()
    assigned = review = 0
    for document_id in ids:
        assignment = route_document(session, document_id, settings)
        if assignment is not None:
            assigned += 1
            review += int(assignment.queue == Queue.REVIEW)
    not_routed = len(ids) - assigned
    message = f"{assigned} assigned ({review} review)"
    return message + (f", {not_routed} not routed" if not_routed else "")
