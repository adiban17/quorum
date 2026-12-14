"""Polling worker: each round ingests new mail, processes every pending packet, refreshes the Excel export and
writes a heartbeat event, then waits --interval seconds. Ctrl+C stops after the current packet."""

from __future__ import annotations

import logging
import signal
import threading
from dataclasses import dataclass, field
from types import FrameType

from sqlalchemy import Engine

from quorum.config import Settings, get_settings
from quorum.db.models import PipelineEvent
from quorum.db.session import get_engine, get_session, init_db
from quorum.db.status import EmailSource, EventStatus
from quorum.export.excel import default_path, export_extractions
from quorum.ingest.run import IngestSummary, run_ingest
from quorum.ingest.sources import EmlFolderSource, ImapSource, MailSource, SourceError
from quorum.pipeline.orchestrator import PacketOutcome, process_pending
from quorum.pipeline.stages import PipelineModels

logger = logging.getLogger(__name__)

STAGE_WORKER = "worker"


@dataclass
class RoundResult:
    source: str
    ingest: IngestSummary | None = None
    source_error: str | None = None
    outcomes: list[PacketOutcome] = field(default_factory=list)
    excel_rows: int | None = None
    excel_error: str | None = None

    @property
    def failed_packets(self) -> list[PacketOutcome]:
        return [o for o in self.outcomes if o.failed]

    @property
    def ok(self) -> bool:
        """No email rolled back, no source error and no packet failed in this round."""
        ingest_failures = self.ingest.failures if self.ingest is not None else []
        return not ingest_failures and self.source_error is None and not self.failed_packets

    def __str__(self) -> str:
        if self.ingest is not None:
            mail = f"{self.ingest.emails_new} new emails ({self.ingest.packets_received} packets)"
            if self.ingest.failures:
                mail += f", {len(self.ingest.failures)} emails failed"
        else:
            mail = f"mail source failed ({self.source_error})"
        done = sum(1 for o in self.outcomes if not o.failed)
        text = f"{self.source}: {mail}; {len(self.outcomes)} packets processed, {done} ok, {len(self.failed_packets)} failed"
        if self.excel_error:
            text += f"; Excel not refreshed ({self.excel_error})"
        return text


def make_source(settings: Settings, name: str, since_days: int | None = None) -> MailSource:
    """ImapSource for imap (reads settings' IMAP account), EmlFolderSource for eml."""
    if name == EmailSource.IMAP:
        return ImapSource(settings, since_days=since_days)
    if name == EmailSource.EML:
        return EmlFolderSource(settings)
    raise ValueError(f"unknown mail source {name!r}; use imap or eml")


def write_heartbeat(engine: Engine, message: str) -> None:
    with get_session(engine) as session:
        session.add(PipelineEvent(packet_id=None, stage=STAGE_WORKER, status=EventStatus.HEARTBEAT, message=message))


def run_round(
    settings: Settings,
    engine: Engine,
    source: str,
    models: PipelineModels | None = None,
    stop: threading.Event | None = None,
    mail_source: MailSource | None = None,
) -> RoundResult:
    """Ingest -> process pending packets -> refresh reports/extractions.xlsx -> heartbeat.

    A mail source error is logged and recorded and the round still processes packets already in the database. A
    failed Excel refresh is a WARNING only. ConfigError (missing IMAP settings or classifier model) propagates."""
    init_db(engine)
    result = RoundResult(source=source)
    try:
        result.ingest = run_ingest(settings, mail_source or make_source(settings, source), engine)
    except SourceError as exc:
        logger.error("worker: mail source %s failed: %s", source, exc)
        result.source_error = str(exc)

    result.outcomes = process_pending(settings, engine, models, stop=stop.is_set if stop is not None else None)

    try:
        with get_session(engine) as session:
            result.excel_rows = export_extractions(session, default_path(settings))
    except Exception as exc:
        logger.warning("worker: Excel export failed: %s: %s", type(exc).__name__, exc, exc_info=True)
        result.excel_error = f"{type(exc).__name__}: {exc}"

    write_heartbeat(engine, str(result))
    logger.info("worker round: %s", result)
    return result


def run_once(
    settings: Settings | None = None,
    source: str = EmailSource.EML,
    engine: Engine | None = None,
    models: PipelineModels | None = None,
) -> RoundResult:
    """One round on settings.paths.db_path (or engine). Defaults: get_settings() and the .eml folder source."""
    settings = settings or get_settings()
    return run_round(settings, engine or get_engine(), source, models)


def run_worker(
    settings: Settings,
    engine: Engine,
    source: str,
    interval: float,
    once: bool = False,
    models: PipelineModels | None = None,
    stop: threading.Event | None = None,
) -> list[RoundResult]:
    """Run rounds until Ctrl+C (or once). The first Ctrl+C lets the current packet finish and ends the loop; a
    second one interrupts at once. Returns the rounds run."""
    stop = stop or threading.Event()
    rounds: list[RoundResult] = []

    def request_stop(signum: int, frame: FrameType | None) -> None:
        if stop.is_set():
            raise KeyboardInterrupt
        logger.warning("worker: stopping after the current packet (Ctrl+C again to stop now)")
        stop.set()

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGINT, request_stop)
    try:
        while not stop.is_set():
            rounds.append(run_round(settings, engine, source, models, stop))
            if once or stop.wait(interval):
                break
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    logger.info("worker: stopped after %d rounds", len(rounds))
    return rounds
