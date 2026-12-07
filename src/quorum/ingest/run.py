"""run_ingest: pull emails from a source and store each one in its own transaction."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field

from sqlalchemy import Engine, select

from quorum.config import ConfigError, Settings
from quorum.db.models import Email
from quorum.db.session import get_engine, get_session, init_db
from quorum.ingest.attachments import IngestResult, ingest_email
from quorum.ingest.sources import KnownFn, MailSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestFailure:
    uid: str
    message: str


@dataclass
class IngestSummary:
    emails_seen: int = 0
    emails_new: int = 0
    emails_duplicate: int = 0
    attachments_saved: int = 0
    duplicate_files: int = 0
    pdfs: int = 0
    zips: int = 0
    zips_rejected: int = 0
    packets_received: int = 0
    packets_failed: int = 0
    failures: list[IngestFailure] = field(default_factory=list)

    def add(self, result: IngestResult) -> None:
        if result.duplicate:
            self.emails_duplicate += 1
            return
        self.emails_new += 1
        self.attachments_saved += result.attachments_saved
        self.duplicate_files += result.duplicate_files
        self.pdfs += result.pdfs
        self.zips += result.zips
        self.zips_rejected += result.zips_rejected
        self.packets_received += result.packets_received
        self.packets_failed += result.packets_failed


def message_id_known(engine: Engine) -> KnownFn:
    """known(message_id): True when an email with that Message-ID is already stored."""

    def known(message_id: str) -> bool:
        with get_session(engine) as session:
            return session.scalar(select(Email.id).where(Email.message_id == message_id)) is not None

    return known


def _check_inbox_dir(settings: Settings) -> None:
    data_dir = settings.paths.data_dir.resolve()
    inbox_dir = settings.paths.inbox_dir.resolve()
    if inbox_dir == data_dir or not inbox_dir.is_relative_to(data_dir):
        raise ConfigError(
            f"paths.inbox_dir ({inbox_dir}) must be a folder inside paths.data_dir ({data_dir})"
        )


def run_ingest(settings: Settings, source: MailSource, engine: Engine | None = None) -> IngestSummary:
    """Ingest every email the source returns. One email = one transaction; mark_done runs after its commit.

    A failing email is rolled back, its inbox folder removed, and recorded in summary.failures; the run goes on.
    """
    _check_inbox_dir(settings)
    engine = engine or get_engine()
    init_db(engine)
    summary = IngestSummary()

    emails = source.fetch_new(known=message_id_known(engine))
    summary.emails_seen = len(emails)
    for raw_email in emails:
        result: IngestResult | None = None
        try:
            with get_session(engine) as session:
                result = ingest_email(session, raw_email, settings)
        except Exception as exc:  # one email must never stop the run
            logger.exception("%s %s: ingest failed, rolled back", raw_email.source, raw_email.uid)
            if result is not None and result.email_dir is not None:  # the commit itself failed
                shutil.rmtree(result.email_dir, ignore_errors=True)
            summary.failures.append(IngestFailure(raw_email.uid, f"{type(exc).__name__}: {exc}"))
            continue
        summary.add(result)
        try:
            source.mark_done(raw_email)
        except Exception:  # committed already; the next run sees a duplicate and retries mark_done
            logger.warning("%s %s: mark_done failed", raw_email.source, raw_email.uid, exc_info=True)
    return summary
