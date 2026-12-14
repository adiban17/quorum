"""Individual pipeline stages. Each takes a Session, flushes and never commits; the caller commits."""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Document, Packet, PipelineEvent
from quorum.db.status import EventStatus, PacketStatus
from quorum.paths import resolve_data_path, to_data_rel
from quorum.pdfutils.pages import extract_page_features
from quorum.split import check_processed_dir, get_splitter
from quorum.split.base import Range, Splitter, starts_to_ranges, write_documents

logger = logging.getLogger(__name__)

STAGE_SPLIT = "split"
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
