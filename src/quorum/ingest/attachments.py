"""Store one email: its raw bytes, every attachment (zip members included) and a packet per PDF.

Files go to inbox_dir/<email_id>/ (raw.eml and <n>_<name>); the database holds paths relative to data_dir
(see quorum.paths). The caller owns the transaction: one email = one transaction.
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import io
import logging
import re
import shutil
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path

import pymupdf
from sqlalchemy import select
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Attachment, Email, Packet
from quorum.db.status import PacketStatus
from quorum.fileio import write_atomic
from quorum.ingest.sources import RawEmail, parse_message_id
from quorum.paths import to_data_rel

logger = logging.getLogger(__name__)

STAGE_INGEST = "ingest"  # current_stage of a packet that FAILED its PDF check at ingest

ZIP_MAGIC = b"PK\x03\x04"
PDF_MAGIC = b"%PDF-"
PDF_MAGIC_WINDOW = 1024
RAW_EML_NAME = "raw.eml"
DEFAULT_FILENAME = "attachment"
MAX_FILENAME_CHARS = 150
PDF_MIME = "application/pdf"
MIB = 1024 * 1024
SYNTHETIC_ID_DOMAIN = "quorum.local"

_DRIVE = re.compile(r"^[A-Za-z]:")
_SEPARATORS = re.compile(r"[\\/]")
_ALLOWED_PUNCTUATION = frozenset(" ._-")


@dataclass
class IngestResult:
    message_id: str
    duplicate: bool = False  # the whole email was already ingested
    email_id: int | None = None
    email_dir: Path | None = None
    attachments_saved: int = 0  # attachment rows written (zips and zip members included)
    duplicate_files: int = 0  # files skipped because their sha256 is already stored
    pdfs: int = 0
    zips: int = 0
    zips_rejected: int = 0
    packets_received: int = 0
    packets_failed: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PdfCheck:
    status: PacketStatus
    page_count: int
    error: str | None = None


class ZipRejected(Exception):
    """The zip breaks a limit or cannot be opened; it is kept as an attachment but no member is used."""


# --------------------------------------------------------------------------- pure helpers


def is_zip_bytes(data: bytes) -> bool:
    return data.startswith(ZIP_MAGIC)


def is_pdf_bytes(data: bytes) -> bool:
    """A PDF has %PDF- within its first 1024 bytes; the file name is never trusted."""
    return PDF_MAGIC in data[:PDF_MAGIC_WINDOW]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def synthesise_message_id(raw: bytes) -> str:
    return f"<{sha256_hex(raw)}@{SYNTHETIC_ID_DOMAIN}>"


def sanitise_filename(name: str | None) -> str:
    """Basename only; keep letters, digits, space, '.', '_' and '-'; empty -> "attachment"."""
    base = _SEPARATORS.split(name or "")[-1]
    kept = "".join(c for c in base if c.isalnum() or c in _ALLOWED_PUNCTUATION).strip(" .")
    if len(kept) > MAX_FILENAME_CHARS:
        stem, dot, ext = kept.rpartition(".")
        if dot and 0 < len(ext) <= 10 and stem:
            kept = stem[: MAX_FILENAME_CHARS - len(ext) - 1].rstrip(" .") + "." + ext
        else:
            kept = kept[:MAX_FILENAME_CHARS].rstrip(" .")
    return kept or DEFAULT_FILENAME


def unsafe_member_name(name: str) -> bool:
    """True for absolute names (/x, \\x, C:x) and names with a '..' part."""
    return name.startswith(("/", "\\")) or bool(_DRIVE.match(name)) or ".." in _SEPARATORS.split(name)


def check_pdf(data: bytes, max_pages: int) -> PdfCheck:
    """RECEIVED with the page count, or FAILED with a reason (page_count 0 when it is unknown)."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError, TypeError) as exc:
        return PdfCheck(PacketStatus.FAILED, 0, f"unreadable PDF: {type(exc).__name__}: {exc}")
    with doc:
        if doc.needs_pass:
            return PdfCheck(PacketStatus.FAILED, 0, "encrypted PDF (password required)")
        pages = doc.page_count
    if pages == 0:
        return PdfCheck(PacketStatus.FAILED, 0, "PDF has no pages")
    if pages > max_pages:
        return PdfCheck(
            PacketStatus.FAILED, pages, f"PDF has {pages} pages, over the limit of max_pdf_pages={max_pages}"
        )
    return PdfCheck(PacketStatus.RECEIVED, pages)


def read_zip(data: bytes, max_files: int, max_mb: float) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Return ([(member name, bytes)], warnings) for the usable members. Raises ZipRejected.

    Directories are skipped; absolute names, '..' parts and unreadable members are skipped with a warning.
    The size limit is checked against the declared sizes: zipfile never returns more than a member's declared
    size, and a member whose real data does not match it fails its CRC check and is skipped.
    """
    limit = int(max_mb * MIB)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, ValueError, OSError) as exc:
        raise ZipRejected(f"not a readable zip: {type(exc).__name__}: {exc}") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > max_files:
            raise ZipRejected(f"zip has {len(infos)} entries, over the limit of max_zip_files={max_files}")
        declared = sum(info.file_size for info in infos)
        if declared > limit:
            raise ZipRejected(
                f"zip expands to {declared / MIB:.1f} MiB, over the limit of max_zip_mb={max_mb:g}"
            )
        members: list[tuple[str, bytes]] = []
        warnings: list[str] = []
        for info in infos:
            if info.is_dir():
                continue
            if unsafe_member_name(info.filename):
                warnings.append(f"zip member {info.filename!r} skipped: unsafe path")
                continue
            try:
                content = archive.read(info)
            except (
                RuntimeError,
                NotImplementedError,
                zipfile.BadZipFile,
                zlib.error,
                OSError,
                EOFError,
            ) as exc:
                warnings.append(f"zip member {info.filename!r} skipped: {type(exc).__name__}: {exc}")
                continue
            members.append((info.filename, content))
    return members, warnings


def _header(message: EmailMessage, name: str) -> str:
    try:
        value = message[name]
    except (ValueError, TypeError, IndexError, AttributeError):  # malformed header
        return ""
    return str(value).strip() if value is not None else ""


def received_at(message: EmailMessage) -> datetime:
    """The Date header as an aware datetime (naive = UTC); now (UTC) when missing or unparseable."""
    try:
        header = message["Date"]
        parsed = getattr(header, "datetime", None) if header is not None else None
    except (ValueError, TypeError, IndexError, AttributeError):
        parsed = None
    if parsed is None:
        return datetime.now(UTC)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _part_bytes(part: EmailMessage) -> bytes:
    payload = part.get_payload(decode=True)
    # Decoded bytes for every leaf part (text included); an attached message (message/rfc822) is kept whole.
    return payload if isinstance(payload, bytes) else part.as_bytes()


# --------------------------------------------------------------------------- ingest_email


class _EmailWriter:
    """Writes the files and rows of one email; the caller's transaction decides whether they stay."""

    def __init__(
        self, session: Session, settings: Settings, row: Email, email_dir: Path, result: IngestResult
    ):
        self.session = session
        self.settings = settings
        self.row = row
        self.email_dir = email_dir
        self.result = result
        self.counter = 0

    def _seen(self, sha: str) -> bool:
        # Autoflush makes files added earlier in this same email visible too.
        return self.session.scalar(select(Attachment.id).where(Attachment.sha256 == sha)) is not None

    def store(
        self, name: str, data: bytes, mime: str, is_pdf: bool, from_zip: bool = False
    ) -> Attachment | None:
        sha = sha256_hex(data)
        if self._seen(sha):
            self.result.duplicate_files += 1
            logger.info(
                "email %s: %s skipped, same sha256 already ingested (%s)", self.row.id, name, sha[:12]
            )
            return None
        self.counter += 1
        path = self.email_dir / f"{self.counter}_{name}"
        write_atomic(path, data)
        attachment = Attachment(
            email=self.row,
            filename=name,
            sha256=sha,
            mime=mime,
            size_bytes=len(data),
            path=to_data_rel(path, self.settings),
            is_pdf=is_pdf,
            from_zip=from_zip,
        )
        self.session.add(attachment)
        self.result.attachments_saved += 1
        return attachment

    def add_pdf(self, name: str, data: bytes, mime: str, from_zip: bool = False) -> None:
        attachment = self.store(name, data, mime, is_pdf=True, from_zip=from_zip)
        if attachment is None:
            return
        self.result.pdfs += 1
        check = check_pdf(data, self.settings.ingest.max_pdf_pages)
        packet = Packet(
            attachment=attachment,
            path=attachment.path,
            page_count=check.page_count,
            status=check.status,
            current_stage=STAGE_INGEST if check.status == PacketStatus.FAILED else None,
            error=check.error,
        )
        self.session.add(packet)
        self.session.flush()
        if check.status == PacketStatus.RECEIVED:
            self.result.packets_received += 1
            logger.info(
                "email %s: packet %s RECEIVED (%d pages) from %s",
                self.row.id,
                packet.id,
                check.page_count,
                attachment.path,
            )
        else:
            self.result.packets_failed += 1
            logger.warning(
                "email %s: packet %s FAILED: %s (%s)", self.row.id, packet.id, check.error, attachment.path
            )

    def add_zip(self, name: str, data: bytes, mime: str) -> None:
        if self.store(name, data, mime, is_pdf=False) is None:
            return  # a duplicate zip is skipped whole: its members were ingested with it before
        self.result.zips += 1
        ingest = self.settings.ingest
        try:
            members, warnings = read_zip(data, ingest.max_zip_files, ingest.max_zip_mb)
        except ZipRejected as exc:
            self.result.zips_rejected += 1
            self._warn(f"{name} rejected: {exc}")
            return
        for warning in warnings:
            self._warn(f"{name}: {warning}")
        for member_name, content in members:
            if not is_pdf_bytes(content):
                logger.info("email %s: %s: member %r is not a PDF, ignored", self.row.id, name, member_name)
                continue
            self.add_pdf(sanitise_filename(member_name), content, PDF_MIME, from_zip=True)

    def add_part(self, part: EmailMessage) -> None:
        data = _part_bytes(part)
        name = sanitise_filename(part.get_filename())
        mime = part.get_content_type()
        if is_zip_bytes(data):
            self.add_zip(name, data, mime)
        elif is_pdf_bytes(data):
            self.add_pdf(name, data, mime)
        else:
            self.store(name, data, mime, is_pdf=False)

    def _warn(self, message: str) -> None:
        self.result.warnings.append(message)
        logger.warning("email %s: %s", self.row.id, message)


def ingest_email(session: Session, raw_email: RawEmail, settings: Settings) -> IngestResult:
    """Store one email and its attachments in the caller's session (flushes, never commits).

    An email whose Message-ID is already stored is skipped whole (result.duplicate). If anything fails, the
    email's inbox folder is removed and the exception propagates so the caller rolls back.
    """
    message = email.message_from_bytes(raw_email.raw, policy=email.policy.default)
    assert isinstance(message, EmailMessage)
    message_id = parse_message_id(_header(message, "Message-ID")) or synthesise_message_id(raw_email.raw)
    result = IngestResult(message_id=message_id)

    if session.scalar(select(Email.id).where(Email.message_id == message_id)) is not None:
        result.duplicate = True
        logger.info(
            "%s %s: Message-ID %s already ingested, skipped", raw_email.source, raw_email.uid, message_id
        )
        return result

    row = Email(
        message_id=message_id,
        sender=_header(message, "From"),
        subject=_header(message, "Subject"),
        received_at=received_at(message),
        source=raw_email.source,
        raw_path="",
    )
    session.add(row)
    session.flush()
    email_dir = settings.paths.inbox_dir / str(row.id)
    result.email_id, result.email_dir = row.id, email_dir
    try:
        if email_dir.exists():
            # Left over from a rolled-back attempt: SQLite reuses the rowid of a rolled-back insert.
            shutil.rmtree(email_dir)
        raw_path = email_dir / RAW_EML_NAME
        write_atomic(raw_path, raw_email.raw)
        row.raw_path = to_data_rel(raw_path, settings)

        writer = _EmailWriter(session, settings, row, email_dir, result)
        for part in message.iter_attachments():
            writer.add_part(part)
        session.flush()
    except BaseException:
        shutil.rmtree(email_dir, ignore_errors=True)
        raise
    logger.info(
        "email %s (%s %s): %d attachments saved, %d duplicate files, %d packets received, %d failed",
        row.id,
        raw_email.source,
        raw_email.uid,
        result.attachments_saved,
        result.duplicate_files,
        result.packets_received,
        result.packets_failed,
    )
    return result
