"""Send packets as emails over SMTP, or write them as .eml files.

Reads packets.jsonl (never the ground-truth manifest) and records every email in sent_log.jsonl.
"""

from __future__ import annotations

import hashlib
import io
import logging
import random
import smtplib
import ssl
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any

import pymupdf

from quorum.config import ConfigError, Settings
from quorum.fileio import write_atomic
from quorum.simulator.files import DatasetError, Row, append_jsonl, read_jsonl, require_jsonl
from quorum.simulator.packets import PACKET_FIELDS, PACKET_OPTIONAL, packets_index_path
from quorum.simulator.render import RENDER_VERSION

logger = logging.getLogger(__name__)

SENT_LOG_NAME = "sent_log.jsonl"
SENT_FIELDS: tuple[str, ...] = (
    "packet_id",
    "sha256",
    "message_id",
    "mode",
    "attachments",
    "zipped",
    "sent_at",
)
MODE_SMTP, MODE_EML = "smtp", "eml"
MODES = (MODE_SMTP, MODE_EML)
SMTP_TIMEOUT_SECONDS = 60
PNG_NAME = "image001.png"
NOTE_NAME = "note.txt"
_ZIP_DATE = (2024, 1, 1, 0, 0, 0)

SUBJECTS = (
    "Documents for review",
    "Scanned filings",
    "Fwd: paperwork",
    "Filings batch",
    "Please process the attached",
    "Docs from this week",
    "Attached documents",
)
BODY_LINES = (
    "Please see attached.",
    "Attached are the documents we discussed.",
    "Sending these over for processing.",
    "Scans attached.",
    "Let me know if anything is missing.",
    "Thanks.",
)
NOTE_LINES = (
    "Scanned at the front desk.",
    "Original copies are on file.",
    "Pages may be out of order.",
    "Forwarded from the shared inbox.",
)

SmtpFactory = Callable[..., Any]


@dataclass(frozen=True)
class BuiltEmail:
    message: EmailMessage
    attachments: list[str]
    zipped: bool


@dataclass
class SendResult:
    matching: int = 0  # packets passing the split/kind filters
    already_sent: int = 0  # of those, already sent in this mode
    sent: int = 0
    zipped: int = 0
    error: str | None = None  # set when an SMTP error stopped the run


def sent_log_path(settings: Settings) -> Path:
    return settings.paths.packets_dir / SENT_LOG_NAME


# --------------------------------------------------------------------------- building


def _require(settings: Settings, mode: str) -> None:
    needed = {"MAIL_USER": settings.mail_user, "MAIL_TO": settings.mail_to}
    if mode == MODE_SMTP:
        needed |= {"SMTP_HOST": settings.smtp_host, "MAIL_APP_PASSWORD": settings.mail_app_password}
    missing = [name for name, value in needed.items() if not value]
    if missing:
        raise ConfigError(f"send-emails --mode {mode} needs {', '.join(missing)} in .env")


def png_bytes(rng: random.Random, width: int = 48, height: int = 32) -> bytes:
    """A small solid-grey PNG (noise attachment)."""
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(rng.randrange(256))
    return pixmap.tobytes("png")


def zip_bytes(member_name: str, data: bytes) -> bytes:
    """A deflated zip holding one member, with a fixed timestamp so the bytes are reproducible."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo(member_name, date_time=_ZIP_DATE)
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, data)
    return buffer.getvalue()


def build_email(packet: Row, pdf_bytes: bytes, settings: Settings, rng: random.Random) -> BuiltEmail:
    """One email for a packet: neutral subject and body, the PDF under its attachment_name, plus noise
    drawn against settings.mail.noise (a PNG, a .txt note, or the PDF zipped)."""
    if not settings.mail_user or not settings.mail_to:
        raise ConfigError("Emails need MAIL_USER and MAIL_TO in .env")
    message = EmailMessage()
    message["From"] = settings.mail_user
    message["To"] = settings.mail_to
    message["Subject"] = rng.choice(SUBJECTS)
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain=settings.mail_user.rpartition("@")[2] or None)
    message.set_content("\n".join(rng.sample(BODY_LINES, rng.randint(1, 2))) + "\n")

    noise = settings.mail.noise
    add_png = rng.random() < noise.png  # always draw all three, in a fixed order
    add_txt = rng.random() < noise.txt
    zipped = rng.random() < noise.zip

    name = packet["attachment_name"]
    if zipped:
        zip_name = f"{Path(name).stem}.zip"
        message.add_attachment(
            zip_bytes(name, pdf_bytes), maintype="application", subtype="zip", filename=zip_name
        )
        attachments = [zip_name]
    else:
        message.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=name)
        attachments = [name]
    if add_png:
        message.add_attachment(png_bytes(rng), maintype="image", subtype="png", filename=PNG_NAME)
        attachments.append(PNG_NAME)
    if add_txt:
        message.add_attachment(rng.choice(NOTE_LINES) + "\n", subtype="plain", filename=NOTE_NAME)
        attachments.append(NOTE_NAME)
    return BuiltEmail(message, attachments, zipped)


# --------------------------------------------------------------------------- selection


def choose_packets(
    packets: Sequence[Row],
    sent: set[tuple[str, str]],
    settings: Settings,
    n: int,
    mode: str,
    split: str | None = None,
    kind: str | None = None,
) -> tuple[list[Row], int, int]:
    """Return (chosen, matching, already_sent). The filtered packets, sorted by packet_id, are shuffled with
    Random(f"{seed}:send:{mode}"); the first n not yet sent in this mode are chosen."""
    order = sorted(
        (
            p
            for p in packets
            if (split is None or p["split"] == split) and (kind is None or p["kind"] == kind)
        ),
        key=lambda p: p["packet_id"],
    )
    random.Random(f"{settings.dataset.seed}:send:{mode}").shuffle(order)
    unsent = [p for p in order if (p["packet_id"], p["sha256"]) not in sent]
    return unsent[:n], len(order), len(order) - len(unsent)


def _load_pdf(packet: Row, settings: Settings) -> bytes:
    path = settings.paths.packets_dir / packet["file"]
    if not path.is_file():
        raise DatasetError(f"{packet['packet_id']}: {path} is missing; run build-dataset --step packets")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != packet["sha256"]:
        raise DatasetError(f"{packet['packet_id']}: {path} does not match packets.jsonl; rebuild the packets")
    return data


# --------------------------------------------------------------------------- sending


def _log_sent(settings: Settings, packet: Row, built: BuiltEmail, mode: str) -> None:
    append_jsonl(
        sent_log_path(settings),
        {
            "packet_id": packet["packet_id"],
            "sha256": packet["sha256"],
            "message_id": built.message["Message-ID"],
            "mode": mode,
            "attachments": built.attachments,
            "zipped": built.zipped,
            "sent_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    logger.info(
        "%s: %s %s (%s)",
        packet["packet_id"],
        "written as .eml" if mode == MODE_EML else "sent by SMTP",
        built.message["Message-ID"],
        ", ".join(built.attachments),
    )


def send_emails(
    settings: Settings,
    n: int,
    mode: str,
    split: str | None = None,
    kind: str | None = None,
    smtp_factory: SmtpFactory = smtplib.SMTP,
    sleep: Callable[[float], None] = time.sleep,
) -> SendResult:
    """Send (smtp) or write (eml) up to n unsent packets. See choose_packets for which ones.

    An SMTP error stops the run; result.error says why and every email already sent stays logged.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    _require(settings, mode)

    packets = require_jsonl(packets_index_path(settings), PACKET_FIELDS, "packets", PACKET_OPTIONAL)
    stale = [p["packet_id"] for p in packets if p["render_version"] != RENDER_VERSION]
    if stale:
        raise DatasetError(
            f"{len(stale)} packets were built from renders older than version {RENDER_VERSION} "
            "(EDGAR wrapper line, a label leak); rebuild with: python -m quorum.cli build-dataset"
        )
    sent = {
        (row["packet_id"], row["sha256"])
        for row in read_jsonl(sent_log_path(settings), SENT_FIELDS)
        if row["mode"] == mode
    }
    chosen, matching, already = choose_packets(packets, sent, settings, n, mode, split, kind)
    result = SendResult(matching=matching, already_sent=already)
    # Build everything first, so a missing or stale packet file fails before any email goes out.
    emails = [
        (
            packet,
            build_email(
                packet,
                _load_pdf(packet, settings),
                settings,
                random.Random(f"{settings.dataset.seed}:{packet['packet_id']}"),
            ),
        )
        for packet in chosen
    ]

    if mode == MODE_EML:
        for packet, built in emails:
            write_atomic(
                settings.paths.eml_outbox_dir / f"{packet['packet_id']}.eml", built.message.as_bytes()
            )
            _log_sent(settings, packet, built, mode)
            result.sent += 1
            result.zipped += built.zipped
        return result

    batch_size = settings.mail.batch_size
    password = settings.mail_app_password
    assert password is not None and settings.smtp_host is not None  # checked by _require
    current: Row | None = None
    try:
        for start in range(0, len(emails), batch_size):
            connection = smtp_factory(settings.smtp_host, settings.smtp_port, timeout=SMTP_TIMEOUT_SECONDS)
            try:
                connection.starttls(context=ssl.create_default_context())
                connection.login(settings.mail_user, password.get_secret_value())
                for packet, built in emails[start : start + batch_size]:
                    current = packet
                    if result.sent:
                        sleep(settings.mail.pause_seconds)
                    connection.send_message(built.message)
                    _log_sent(settings, packet, built, mode)
                    result.sent += 1
                    result.zipped += built.zipped
                current = None
            finally:
                try:
                    connection.quit()
                except (smtplib.SMTPException, OSError):
                    logger.debug("Ignoring error from SMTP quit", exc_info=True)
    except (smtplib.SMTPException, OSError) as exc:
        where = current["packet_id"] if current is not None else "connection"
        result.error = f"{where}: {type(exc).__name__}: {exc}"
        logger.error("SMTP failed at %s; stopping after %d sent", result.error, result.sent)
    return result
