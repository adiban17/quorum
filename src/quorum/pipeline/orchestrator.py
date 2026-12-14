"""Run packets through every pipeline stage: split -> classify -> extract -> reconcile -> route.

One transaction per stage: the stage's writes, the packet's status / current_stage and its pipeline event are
committed together. A stage that raises is rolled back completely; then the packet is marked FAILED (current_stage
= that stage, error "<stage>: <Type>: <message>") with a FAILED event in a fresh transaction, and the packet stops.
Because each stage's output is committed with the status that names it, a worker killed mid-packet resumes from
the next stage on its next round.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Document, Packet, PipelineEvent
from quorum.db.session import get_session
from quorum.db.status import EventStatus, PacketStatus
from quorum.pipeline.stages import (
    STAGE_CLASSIFY,
    STAGE_EXTRACT,
    STAGE_RECONCILE,
    STAGE_ROUTE,
    STAGE_SPLIT,
    PipelineModels,
    StageRecorded,
    classify_packet,
    extract_packet,
    load_models,
    reconcile_packet,
    route_packet,
    split_stage,
)

if TYPE_CHECKING:
    from quorum.pipeline.worker import RoundResult

logger = logging.getLogger(__name__)

StageFn = Callable[[Session, Packet, Settings, PipelineModels], str]


@dataclass(frozen=True)
class StageSpec:
    name: str
    run: StageFn
    status: PacketStatus  # the packet's status once the stage has succeeded


STAGES: tuple[StageSpec, ...] = (
    StageSpec(STAGE_SPLIT, split_stage, PacketStatus.SPLIT),
    StageSpec(STAGE_CLASSIFY, classify_packet, PacketStatus.CLASSIFIED),
    StageSpec(STAGE_EXTRACT, extract_packet, PacketStatus.EXTRACTED),
    StageSpec(STAGE_RECONCILE, reconcile_packet, PacketStatus.RECONCILED),
    StageSpec(STAGE_ROUTE, route_packet, PacketStatus.ROUTED),
)
STAGE_NAMES: tuple[str, ...] = tuple(spec.name for spec in STAGES)
FINAL_STATUSES = frozenset({PacketStatus.ROUTED, PacketStatus.FAILED})
# The status a packet has right before each stage runs (reprocess resets the packet to it).
STATUS_BEFORE: dict[str, PacketStatus] = {
    STAGE_SPLIT: PacketStatus.RECEIVED,
    **{spec.name: STAGES[i].status for i, spec in enumerate(STAGES[1:])},
}
RESUME_FROM: dict[PacketStatus, str] = {status: stage for stage, status in STATUS_BEFORE.items()}


class ReprocessError(RuntimeError):
    """A packet cannot be re-run from the requested stage (unknown stage, or no documents to start from)."""


@dataclass(frozen=True)
class PacketOutcome:
    packet_id: int
    status: PacketStatus | None  # None when processing broke outside a stage (status unknown)
    stages: tuple[str, ...] = ()  # the stages that succeeded in this run
    failed_stage: str | None = None
    error: str | None = None

    @property
    def failed(self) -> bool:
        return self.status == PacketStatus.FAILED or (self.status is None and self.error is not None)


def start_stage(status: PacketStatus) -> str | None:
    """The stage a packet in this status continues with; None for ROUTED and FAILED."""
    return RESUME_FROM.get(status)


def _ms(began: float) -> int:
    return round((time.perf_counter() - began) * 1000)


def _record_failure(session: Session, packet_id: int, stage: str, error: str, ms: int) -> None:
    packet = session.get(Packet, packet_id)
    if packet is None:  # deleted meanwhile (reset-demo); nothing to mark
        return
    packet.status = PacketStatus.FAILED
    packet.current_stage = stage
    packet.error = error
    session.add(
        PipelineEvent(packet_id=packet_id, stage=stage, status=EventStatus.FAILED, message=error, duration_ms=ms)
    )
    session.commit()


def process_packet(
    session: Session,
    packet_id: int,
    settings: Settings,
    models: PipelineModels | None = None,
    from_stage: str | None = None,
) -> PacketOutcome:
    """Run the packet from its current stage (or from_stage) to route, committing after every stage.

    from_stage resets the packet to the status before that stage (committed first) and clears its error; a stage
    after split needs the packet's documents (else ReprocessError). Unknown ids raise LookupError. Models are
    loaded with load_models when not given, before anything is written (ConfigError propagates).
    """
    packet = session.get(Packet, packet_id)
    if packet is None:
        raise LookupError(f"packet {packet_id} not found")
    if from_stage is not None:
        if from_stage not in STATUS_BEFORE:
            raise ReprocessError(f"unknown stage {from_stage!r}; use one of {', '.join(STAGE_NAMES)}")
        if from_stage != STAGE_SPLIT:
            documents = session.scalar(select(func.count(Document.id)).where(Document.packet_id == packet_id))
            if not documents:
                raise ReprocessError(f"packet {packet_id} has no documents; reprocess it from split")
        first = from_stage
    else:
        resume = start_stage(packet.status)
        if resume is None:
            return PacketOutcome(packet_id, packet.status)
        first = resume

    models = models or load_models(settings)
    if from_stage is not None:
        packet.status = STATUS_BEFORE[from_stage]
        packet.error = None
        session.commit()
        logger.info("packet_id=%s: reprocessing from %s", packet_id, from_stage)

    ran: list[str] = []
    for spec in STAGES[STAGE_NAMES.index(first) :]:
        began = time.perf_counter()
        try:
            packet = session.get(Packet, packet_id)
            if packet is None:
                raise LookupError(f"packet {packet_id} disappeared")
            message = spec.run(session, packet, settings, models)
            packet = session.get(Packet, packet_id)
            assert packet is not None
            packet.status = spec.status
            packet.current_stage = spec.name
            packet.error = None
            ms = _ms(began)
            if spec.name != STAGE_SPLIT:  # split_packet writes its own STARTED / OK events
                session.add(
                    PipelineEvent(
                        packet_id=packet_id, stage=spec.name, status=EventStatus.OK, message=message, duration_ms=ms
                    )
                )
            session.commit()
        except StageRecorded as exc:  # split_packet already set FAILED and wrote its FAILED event
            session.commit()
            logger.warning("packet_id=%s: stage %s FAILED: %s", packet_id, spec.name, exc)
            return PacketOutcome(packet_id, PacketStatus.FAILED, tuple(ran), spec.name, str(exc))
        except Exception as exc:
            ms = _ms(began)
            session.rollback()
            logger.exception("packet_id=%s: stage %s failed after %d ms", packet_id, spec.name, ms)
            error = f"{spec.name}: {type(exc).__name__}: {exc}"
            _record_failure(session, packet_id, spec.name, error, ms)
            return PacketOutcome(packet_id, PacketStatus.FAILED, tuple(ran), spec.name, error)
        except BaseException:  # Ctrl-C or shutdown inside a stage: keep only the committed stages
            session.rollback()
            logger.warning("packet_id=%s: interrupted during %s; it resumes there next time", packet_id, spec.name)
            raise
        ran.append(spec.name)
        logger.info("packet_id=%s: %s ok in %d ms: %s", packet_id, spec.name, ms, message)
    return PacketOutcome(packet_id, PacketStatus.ROUTED, tuple(ran))


def pending_packet_ids(engine: Engine) -> list[int]:
    """Every packet that is not ROUTED or FAILED, by id."""
    with get_session(engine) as session:
        return list(
            session.scalars(
                select(Packet.id).where(Packet.status.not_in(list(FINAL_STATUSES))).order_by(Packet.id)
            )
        )


def process_pending(
    settings: Settings,
    engine: Engine,
    models: PipelineModels | None = None,
    stop: Callable[[], bool] | None = None,
) -> list[PacketOutcome]:
    """Process every pending packet, each in its own session. stop() is checked before each packet.

    Models are loaded only when a packet is pending. An error outside the stages (a failed commit) is logged with
    the packet id and the run goes on."""
    ids = pending_packet_ids(engine)
    if not ids:
        return []
    models = models or load_models(settings)
    outcomes: list[PacketOutcome] = []
    for index, packet_id in enumerate(ids, start=1):
        if stop is not None and stop():
            logger.info("stop requested; %d of %d pending packets left for the next run", len(ids) - index + 1, len(ids))
            break
        try:
            with get_session(engine) as session:
                outcome = process_packet(session, packet_id, settings, models)
        except Exception as exc:
            logger.exception("packet_id=%s: processing failed outside a stage", packet_id)
            outcome = PacketOutcome(packet_id, None, error=f"{type(exc).__name__}: {exc}")
        outcomes.append(outcome)
    return outcomes


def reprocess(
    settings: Settings, engine: Engine, packet_id: int, from_stage: str, models: PipelineModels | None = None
) -> PacketOutcome:
    """Re-run one packet from from_stage to route (ReprocessError / LookupError when that is impossible)."""
    with get_session(engine) as session:
        return process_packet(session, packet_id, settings, models, from_stage=from_stage)


def run_once(
    settings: Settings | None = None,
    source: str = "eml",
    engine: Engine | None = None,
    models: PipelineModels | None = None,
) -> RoundResult:
    """One worker round (ingest, process, Excel, heartbeat); see quorum.pipeline.worker.run_once.

    The Control page calls this with no arguments: get_settings(), its db_path and the .eml folder source."""
    from quorum.pipeline.worker import run_once as worker_run_once

    return worker_run_once(settings, source, engine, models)
