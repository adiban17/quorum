"""Mail sources: the IMAP inbox (a Gmail label) and a folder of local .eml files.

A source hands out RawEmail objects; run_ingest stores each one in its own transaction and calls
mark_done(raw_email) only after that transaction has committed.
"""

from __future__ import annotations

import email
import email.policy
import imaplib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from quorum.config import ConfigError, Settings
from quorum.db.status import EmailSource

logger = logging.getLogger(__name__)

DONE_DIR_NAME = "done"
FETCH_BODY = "(BODY.PEEK[])"  # PEEK: fetching never sets \Seen
FETCH_MESSAGE_ID = "(BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)])"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

KnownFn = Callable[[str], bool]
ImapFactory = Callable[[str], Any]


class SourceError(RuntimeError):
    """A mail source could not be read (connection, login, protocol)."""


class ImapError(SourceError):
    """The IMAP server refused or failed a command."""


@dataclass(frozen=True)
class RawEmail:
    uid: str  # IMAP UID, or the .eml file name
    raw: bytes
    source: EmailSource


class MailSource(Protocol):
    def fetch_new(self, known: KnownFn | None = None) -> list[RawEmail]:
        """Emails to ingest. known(message_id) -> True lets a source skip emails already stored."""
        ...

    def mark_done(self, raw_email: RawEmail) -> None:
        """Called only after the email's database transaction has committed."""
        ...


def parse_message_id(value: object) -> str | None:
    """The Message-ID header value, stripped; None when missing or blank."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def imap_date(day: date) -> str:
    """IMAP date (RFC 3501), e.g. 07-Dec-2026, with English month names whatever the locale."""
    return f"{day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"


def _quote_mailbox(name: str) -> str:
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _fetched_bytes(data: list[Any]) -> bytes | None:
    """The literal from a UID FETCH response: [(b'1 (UID 5 BODY[] {123}', b'...'), b')']."""
    for item in data or []:
        if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
            return item[1]
    return None


class ImapSource:
    """Reads the Gmail label settings.mail_label over IMAP SSL, read-only and without marking anything read.

    Dedupe is by Message-ID in the database, so mark_done does nothing.
    """

    def __init__(
        self,
        settings: Settings,
        since_days: int | None = None,
        imap_factory: ImapFactory = imaplib.IMAP4_SSL,
        today: date | None = None,
    ) -> None:
        missing = [
            name
            for name, value in (
                ("IMAP_HOST", settings.imap_host),
                ("MAIL_USER", settings.mail_user),
                ("MAIL_APP_PASSWORD", settings.mail_app_password),
            )
            if not value
        ]
        if missing:
            raise ConfigError(f"ingest --source imap needs {', '.join(missing)} in .env")
        self._settings = settings
        self._since_days = settings.ingest.since_days if since_days is None else since_days
        self._factory = imap_factory
        self._today = today

    def _since(self) -> date:
        today = self._today or datetime.now(UTC).date()
        return today - timedelta(days=self._since_days)

    def fetch_new(self, known: KnownFn | None = None) -> list[RawEmail]:
        settings = self._settings
        assert settings.imap_host and settings.mail_user and settings.mail_app_password  # checked in __init__
        label = settings.mail_label
        since = imap_date(self._since())
        try:
            imap = self._factory(settings.imap_host)
        except (OSError, imaplib.IMAP4.error) as exc:
            raise ImapError(f"Cannot connect to {settings.imap_host}: {type(exc).__name__}: {exc}") from exc
        try:
            try:
                imap.login(settings.mail_user, settings.mail_app_password.get_secret_value())
            except imaplib.IMAP4.error as exc:
                raise ImapError(f"IMAP login as {settings.mail_user} failed: {exc}") from exc
            self._ok(imap.select(_quote_mailbox(label), readonly=True), f"select label {label!r}")
            data = self._ok(imap.uid("SEARCH", "SINCE", since), f"search SINCE {since}")
            uids = [uid.decode() for uid in (data[0] or b"").split()] if data else []

            emails: list[RawEmail] = []
            skipped = 0
            for uid in uids:
                if known is not None:
                    header = _fetched_bytes(self._ok(imap.uid("FETCH", uid, FETCH_MESSAGE_ID), f"UID {uid}"))
                    message_id = parse_message_id(
                        email.message_from_bytes(header or b"", policy=email.policy.default)["Message-ID"]
                    )
                    if message_id is not None and known(message_id):
                        skipped += 1
                        continue
                raw = _fetched_bytes(self._ok(imap.uid("FETCH", uid, FETCH_BODY), f"UID {uid}"))
                if raw is None:
                    raise ImapError(f"UID {uid}: the server returned no message body")
                emails.append(RawEmail(uid=uid, raw=raw, source=EmailSource.IMAP))
        except (OSError, imaplib.IMAP4.error) as exc:
            raise ImapError(f"IMAP error on {settings.imap_host}: {type(exc).__name__}: {exc}") from exc
        finally:
            try:
                imap.logout()
            except (OSError, imaplib.IMAP4.error):
                logger.debug("Ignoring error from IMAP logout", exc_info=True)
        logger.info(
            "IMAP %s as %s, label %r: %d emails since %s, %d already ingested, %d fetched",
            settings.imap_host,
            settings.mail_user,
            label,
            len(uids),
            since,
            skipped,
            len(emails),
        )
        return emails

    @staticmethod
    def _ok(response: tuple[str, list[Any]], what: str) -> list[Any]:
        status, data = response
        if status != "OK":
            raise ImapError(f"IMAP {what} failed: {status} {data!r}")
        return data

    def mark_done(self, raw_email: RawEmail) -> None:
        return None


class EmlFolderSource:
    """Reads *.eml files from settings.paths.eml_outbox_dir; mark_done moves a file into done/."""

    def __init__(self, settings: Settings) -> None:
        self._dir: Path = settings.paths.eml_outbox_dir

    @property
    def done_dir(self) -> Path:
        return self._dir / DONE_DIR_NAME

    def fetch_new(self, known: KnownFn | None = None) -> list[RawEmail]:
        if not self._dir.is_dir():
            logger.info("No .eml folder at %s; nothing to ingest", self._dir)
            return []
        paths = sorted(p for p in self._dir.glob("*.eml") if p.is_file())
        logger.info("%d .eml files in %s", len(paths), self._dir)
        return [RawEmail(uid=p.name, raw=p.read_bytes(), source=EmailSource.EML) for p in paths]

    def mark_done(self, raw_email: RawEmail) -> None:
        self.done_dir.mkdir(parents=True, exist_ok=True)
        os.replace(self._dir / raw_email.uid, self.done_dir / raw_email.uid)
