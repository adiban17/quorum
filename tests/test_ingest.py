"""Tests for quorum.ingest.attachments (ingest_email) and quorum.ingest.run (run_ingest).

No network: emails are built in memory and every file goes under tmp_path.
"""

from __future__ import annotations

import random
import re
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import Engine, func, select

from conftest import make_eml, pdf_bytes, write_rendered_dataset, zip_of
from quorum.config import ConfigError, Settings
from quorum.db.models import Attachment, Email, Packet
from quorum.db.session import get_session
from quorum.db.status import EmailSource, PacketStatus
from quorum.ingest import attachments as attachments_module
from quorum.ingest.attachments import (
    IngestResult,
    ZipRejected,
    ingest_email,
    read_zip,
    received_at,
    sanitise_filename,
    synthesise_message_id,
    unsafe_member_name,
)
from quorum.ingest.run import run_ingest
from quorum.ingest.sources import KnownFn, RawEmail
from quorum.paths import resolve_data_path
from quorum.simulator.files import read_jsonl
from quorum.simulator.mailer import build_email, png_bytes
from quorum.simulator.packets import PACKET_FIELDS, build_packets, packets_index_path

PDF = "application/pdf"


class ListSource:
    """A MailSource serving fixed emails and recording mark_done calls."""

    def __init__(self, emails: list[RawEmail]) -> None:
        self.emails = emails
        self.done: list[str] = []
        self.known_seen: KnownFn | None = None

    def fetch_new(self, known: KnownFn | None = None) -> list[RawEmail]:
        self.known_seen = known
        return list(self.emails)

    def mark_done(self, raw_email: RawEmail) -> None:
        self.done.append(raw_email.uid)


def _raw(data: bytes, uid: str = "1.eml") -> RawEmail:
    return RawEmail(uid=uid, raw=data, source=EmailSource.EML)


def _ingest(engine: Engine, settings: Settings, data: bytes, uid: str = "1.eml") -> IngestResult:
    with get_session(engine) as session:
        return ingest_email(session, _raw(data, uid), settings)


def _all(engine: Engine, model: type) -> list:
    with get_session(engine) as session:
        return list(session.scalars(select(model).order_by(model.id)))


def _count(engine: Engine, model: type) -> int:
    with get_session(engine) as session:
        return session.scalar(select(func.count()).select_from(model)) or 0


def _with_ingest(settings: Settings, **changes: object) -> Settings:
    return settings.model_copy(update={"ingest": settings.ingest.model_copy(update=changes)})


def _inbox_files(settings: Settings) -> set[str]:
    data_dir = settings.paths.data_dir
    return {p.relative_to(data_dir).as_posix() for p in settings.paths.inbox_dir.rglob("*") if p.is_file()}


# --------------------------------------------------------------------------- one email


def test_pdf_attachment_becomes_received_packet(sec_settings: Settings, db_engine: Engine) -> None:
    pdf = pdf_bytes(3)

    result = _ingest(db_engine, sec_settings, make_eml([("scan0001.pdf", pdf, PDF)]))

    assert (result.attachments_saved, result.pdfs, result.packets_received) == (1, 1, 1)
    [email] = _all(db_engine, Email)
    [attachment] = _all(db_engine, Attachment)
    [packet] = _all(db_engine, Packet)
    assert email.message_id == "<msg-1@test.example>"
    assert (email.sender, email.subject, email.source) == (
        "sender@example.com",
        "Documents for review",
        EmailSource.EML,
    )
    assert email.received_at.replace(tzinfo=UTC) == datetime(2026, 12, 7, 10, 30, tzinfo=UTC)
    assert email.raw_path == f"inbox/{email.id}/raw.eml"
    assert attachment.filename == "scan0001.pdf"
    assert attachment.path == f"inbox/{email.id}/1_scan0001.pdf"
    assert (attachment.is_pdf, attachment.from_zip, attachment.mime) == (True, False, PDF)
    assert attachment.size_bytes == len(pdf)
    assert resolve_data_path(attachment.path, sec_settings).read_bytes() == pdf
    assert resolve_data_path(email.raw_path, sec_settings).is_file()
    assert (packet.status, packet.page_count, packet.error) == (PacketStatus.RECEIVED, 3, None)
    assert (packet.attachment_id, packet.path) == (attachment.id, attachment.path)


def test_zipped_pdf_gives_zip_row_member_row_and_one_packet(
    sec_settings: Settings, db_engine: Engine
) -> None:
    pdf = pdf_bytes(2)
    archive = zip_of([("scan0001.pdf", pdf)])

    result = _ingest(db_engine, sec_settings, make_eml([("scan0001.zip", archive, "application/zip")]))

    assert (result.zips, result.pdfs, result.attachments_saved, result.packets_received) == (1, 1, 2, 1)
    zip_row, member = _all(db_engine, Attachment)
    assert (zip_row.filename, zip_row.is_pdf, zip_row.from_zip) == ("scan0001.zip", False, False)
    assert zip_row.path.endswith("/1_scan0001.zip")
    assert (member.filename, member.is_pdf, member.from_zip, member.mime) == ("scan0001.pdf", True, True, PDF)
    assert member.path.endswith("/2_scan0001.pdf")
    assert resolve_data_path(member.path, sec_settings).read_bytes() == pdf
    [packet] = _all(db_engine, Packet)
    assert (packet.attachment_id, packet.page_count, packet.status) == (member.id, 2, PacketStatus.RECEIVED)


def test_same_pdf_in_two_emails_is_a_duplicate_file(sec_settings: Settings, db_engine: Engine) -> None:
    pdf = pdf_bytes(2)
    _ingest(db_engine, sec_settings, make_eml([("a.pdf", pdf, PDF)], message_id="<a@test>"))

    second = _ingest(db_engine, sec_settings, make_eml([("b.pdf", pdf, PDF)], message_id="<b@test>"), "2.eml")

    assert (second.duplicate, second.duplicate_files, second.attachments_saved) == (False, 1, 0)
    assert (_count(db_engine, Email), _count(db_engine, Attachment), _count(db_engine, Packet)) == (2, 1, 1)
    assert not (sec_settings.paths.inbox_dir / str(second.email_id) / "1_b.pdf").exists()


def test_same_pdf_twice_in_one_email_is_stored_once(sec_settings: Settings, db_engine: Engine) -> None:
    pdf = pdf_bytes(1)
    data = make_eml([("a.pdf", pdf, PDF), ("a.zip", zip_of([("a.pdf", pdf)]), "application/zip")])

    result = _ingest(db_engine, sec_settings, data)

    assert (result.attachments_saved, result.duplicate_files, result.packets_received) == (2, 1, 1)


def test_duplicate_zip_is_skipped_whole(sec_settings: Settings, db_engine: Engine) -> None:
    archive = zip_of([("x.pdf", pdf_bytes(1))])
    _ingest(db_engine, sec_settings, make_eml([("x.zip", archive, "application/zip")], message_id="<a@test>"))

    second = _ingest(
        db_engine, sec_settings, make_eml([("y.zip", archive, "application/zip")], message_id="<b@test>"), "2"
    )

    assert (second.duplicate_files, second.zips, second.pdfs) == (1, 0, 0)
    assert (_count(db_engine, Attachment), _count(db_engine, Packet)) == (2, 1)


def test_file_named_pdf_that_is_not_a_pdf_gets_no_packet(sec_settings: Settings, db_engine: Engine) -> None:
    result = _ingest(db_engine, sec_settings, make_eml([("report.pdf", b"just some text", PDF)]))

    [attachment] = _all(db_engine, Attachment)
    assert (attachment.is_pdf, result.pdfs, _count(db_engine, Packet)) == (False, 0, 0)


def test_pdf_detected_by_content_not_extension(sec_settings: Settings, db_engine: Engine) -> None:
    _ingest(db_engine, sec_settings, make_eml([("scan.bin", pdf_bytes(2), "application/octet-stream")]))

    [packet] = _all(db_engine, Packet)
    assert (packet.status, packet.page_count) == (PacketStatus.RECEIVED, 2)


def test_encrypted_pdf_becomes_failed_packet(sec_settings: Settings, db_engine: Engine) -> None:
    locked = pdf_bytes(2, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")

    result = _ingest(db_engine, sec_settings, make_eml([("locked.pdf", locked, PDF)]))

    [packet] = _all(db_engine, Packet)
    assert (packet.status, packet.page_count) == (PacketStatus.FAILED, 0)
    assert packet.error == "encrypted PDF (password required)"
    assert (result.packets_failed, result.packets_received) == (1, 0)
    assert resolve_data_path(packet.path, sec_settings).read_bytes() == locked  # kept for inspection


def test_owner_password_only_pdf_is_accepted(sec_settings: Settings, db_engine: Engine) -> None:
    restricted = pdf_bytes(2, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner")

    _ingest(db_engine, sec_settings, make_eml([("restricted.pdf", restricted, PDF)]))

    [packet] = _all(db_engine, Packet)
    assert (packet.status, packet.page_count) == (PacketStatus.RECEIVED, 2)


def test_too_many_pages_becomes_failed_packet(sec_settings: Settings, db_engine: Engine) -> None:
    settings = _with_ingest(sec_settings, max_pdf_pages=2)

    _ingest(db_engine, settings, make_eml([("long.pdf", pdf_bytes(3), PDF)]))

    [packet] = _all(db_engine, Packet)
    assert (packet.status, packet.page_count) == (PacketStatus.FAILED, 3)
    assert packet.error == "PDF has 3 pages, over the limit of max_pdf_pages=2"


def test_unreadable_pdf_becomes_failed_packet(sec_settings: Settings, db_engine: Engine) -> None:
    _ingest(db_engine, sec_settings, make_eml([("broken.pdf", b"%PDF-1.7 this is not really a pdf", PDF)]))

    [packet] = _all(db_engine, Packet)
    assert packet.status == PacketStatus.FAILED
    assert packet.error is not None and packet.error.startswith("unreadable PDF: ")


def test_png_and_txt_noise_are_rows_without_packets(sec_settings: Settings, db_engine: Engine) -> None:
    data = make_eml(
        [
            ("Q1 pack.pdf", pdf_bytes(1), PDF),
            ("image001.png", png_bytes(random.Random(1)), "image/png"),
            ("note.txt", b"Scanned at the front desk.\n", "text/plain"),
        ]
    )

    result = _ingest(db_engine, sec_settings, data)

    rows = _all(db_engine, Attachment)
    assert [(a.filename, a.is_pdf, a.mime) for a in rows] == [
        ("Q1 pack.pdf", True, PDF),
        ("image001.png", False, "image/png"),
        ("note.txt", False, "text/plain"),
    ]
    assert resolve_data_path(rows[2].path, sec_settings).read_bytes() == b"Scanned at the front desk.\n"
    assert (result.attachments_saved, result.packets_received, _count(db_engine, Packet)) == (3, 1, 1)


def test_missing_message_id_is_synthesised_and_reingest_skipped(
    sec_settings: Settings, db_engine: Engine
) -> None:
    data = make_eml([("a.pdf", pdf_bytes(1), PDF)], message_id=None)

    first = _ingest(db_engine, sec_settings, data)
    second = _ingest(db_engine, sec_settings, data, "again.eml")

    assert first.message_id == synthesise_message_id(data)
    assert re.fullmatch(r"<[0-9a-f]{64}@quorum\.local>", first.message_id)
    assert (second.duplicate, second.email_id) == (True, None)
    assert (_count(db_engine, Email), _count(db_engine, Attachment)) == (1, 1)


def test_missing_subject_and_date_fall_back(sec_settings: Settings, db_engine: Engine) -> None:
    before = datetime.now(UTC) - timedelta(seconds=5)

    _ingest(db_engine, sec_settings, make_eml(subject=None, date=None))

    [email] = _all(db_engine, Email)
    assert email.subject == ""
    assert email.received_at.replace(tzinfo=UTC) >= before


def test_received_at_treats_naive_dates_as_utc() -> None:
    message = EmailMessage()
    message["Date"] = "Mon, 07 Dec 2026 10:30:00 -0000"  # RFC 5322: no zone information
    assert received_at(message) == datetime(2026, 12, 7, 10, 30, tzinfo=UTC)


def test_leftover_inbox_folder_is_cleared(sec_settings: Settings, db_engine: Engine) -> None:
    leftover = sec_settings.paths.inbox_dir / "1" / "9_stale.pdf"
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"from a rolled-back attempt")

    result = _ingest(db_engine, sec_settings, make_eml([("a.pdf", pdf_bytes(1), PDF)]))

    assert result.email_id == 1
    assert not leftover.exists()
    assert _inbox_files(sec_settings) == {"inbox/1/raw.eml", "inbox/1/1_a.pdf"}


# --------------------------------------------------------------------------- zips


def test_zip_member_with_dotdot_or_absolute_path_is_skipped(
    sec_settings: Settings, db_engine: Engine
) -> None:
    archive = zip_of(
        [
            ("../evil.pdf", pdf_bytes(1, "evil")),
            ("/abs.pdf", pdf_bytes(1, "abs")),
            ("ok/good.pdf", pdf_bytes(1)),
        ]
    )

    result = _ingest(db_engine, sec_settings, make_eml([("pack.zip", archive, "application/zip")]))

    names = [a.filename for a in _all(db_engine, Attachment)]
    assert names == ["pack.zip", "good.pdf"]
    assert result.packets_received == 1
    assert any("'../evil.pdf'" in w and "unsafe path" in w for w in result.warnings)
    assert any("'/abs.pdf'" in w for w in result.warnings)
    assert not list(sec_settings.project_root.rglob("evil.pdf"))


def test_zip_with_too_many_files_is_rejected(sec_settings: Settings, db_engine: Engine) -> None:
    settings = _with_ingest(sec_settings, max_zip_files=2)
    archive = zip_of([(f"{n}.pdf", pdf_bytes(1, str(n))) for n in range(3)])

    result = _ingest(db_engine, settings, make_eml([("many.zip", archive, "application/zip")]))

    assert (result.zips, result.zips_rejected, result.pdfs) == (1, 1, 0)
    [zip_row] = _all(db_engine, Attachment)
    assert zip_row.filename == "many.zip"
    assert _count(db_engine, Packet) == 0
    assert "3 entries, over the limit of max_zip_files=2" in result.warnings[0]


def test_zip_over_size_limit_is_rejected() -> None:
    archive = zip_of([("big.pdf", b"%PDF-" + b"0" * 5000)])
    with pytest.raises(ZipRejected, match="max_zip_mb"):
        read_zip(archive, max_files=50, max_mb=0.001)


def test_zip_member_that_understates_its_size_is_skipped() -> None:
    archive = bytearray(zip_of([("big.pdf", b"%PDF-" + b"0" * 5000), ("ok.pdf", b"%PDF-1")]))
    # Shrink big.pdf's declared uncompressed size in the central directory (offset 24 in the entry).
    central = archive.find(b"PK\x01\x02")
    archive[central + 24 : central + 28] = (10).to_bytes(4, "little")

    members, warnings = read_zip(bytes(archive), max_files=50, max_mb=0.001)

    assert [name for name, _data in members] == ["ok.pdf"]
    assert "'big.pdf' skipped: BadZipFile" in warnings[0]


def test_unreadable_zip_is_kept_but_rejected(sec_settings: Settings, db_engine: Engine) -> None:
    result = _ingest(
        db_engine, sec_settings, make_eml([("bad.zip", b"PK\x03\x04 truncated", "application/zip")])
    )

    assert (result.zips, result.zips_rejected, _count(db_engine, Attachment)) == (1, 1, 1)


def test_non_pdf_zip_members_are_ignored(sec_settings: Settings, db_engine: Engine) -> None:
    archive = zip_of([("readme.txt", b"hello"), ("dir/", b""), ("a.pdf", pdf_bytes(1))])

    _ingest(db_engine, sec_settings, make_eml([("mixed.zip", archive, "application/zip")]))

    assert [a.filename for a in _all(db_engine, Attachment)] == ["mixed.zip", "a.pdf"]


@pytest.mark.parametrize(
    ("name", "unsafe"),
    [
        ("../evil.pdf", True),
        ("a/../../evil.pdf", True),
        ("a\\..\\evil.pdf", True),
        ("/etc/x.pdf", True),
        ("\\x.pdf", True),
        ("C:/x.pdf", True),
        ("a/b.pdf", False),
        ("a..b.pdf", False),
    ],
)
def test_unsafe_member_name(name: str, unsafe: bool) -> None:
    assert unsafe_member_name(name) is unsafe


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("scan0001.pdf", "scan0001.pdf"),
        ("Q2 pack.pdf", "Q2 pack.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\docs_2026_01_02.pdf", "docs_2026_01_02.pdf"),
        ("we!rd$na*me?.pdf", "werdname.pdf"),
        ("résumé.pdf", "résumé.pdf"),
        ("..", "attachment"),
        ("a/b/", "attachment"),
        ("", "attachment"),
        (None, "attachment"),
        (" .hidden. ", "hidden"),
    ],
)
def test_sanitise_filename(raw: str | None, clean: str) -> None:
    assert sanitise_filename(raw) == clean


def test_sanitise_filename_caps_length_and_keeps_extension() -> None:
    name = sanitise_filename("x" * 300 + ".pdf")
    assert len(name) == 150
    assert name.endswith("x.pdf")


# --------------------------------------------------------------------------- run_ingest


def _three_emails() -> list[RawEmail]:
    return [
        _raw(make_eml([("a.pdf", pdf_bytes(1, "a"), PDF)], message_id="<a@test>"), "a.eml"),
        _raw(make_eml([("b.pdf", pdf_bytes(2, "b"), PDF)], message_id="<b@test>"), "b.eml"),
        _raw(make_eml([("c.pdf", pdf_bytes(3, "c"), PDF)], message_id="<c@test>"), "c.eml"),
    ]


def test_rerunning_ingest_adds_no_rows(sec_settings: Settings, db_engine: Engine) -> None:
    source = ListSource(_three_emails())

    first = run_ingest(sec_settings, source, db_engine)
    counts = (_count(db_engine, Email), _count(db_engine, Attachment), _count(db_engine, Packet))
    files = _inbox_files(sec_settings)
    second = run_ingest(sec_settings, source, db_engine)

    assert (first.emails_seen, first.emails_new, first.packets_received, first.pdfs) == (3, 3, 3, 3)
    assert (second.emails_seen, second.emails_new, second.emails_duplicate) == (3, 0, 3)
    assert (second.attachments_saved, second.packets_received) == (0, 0)
    assert counts == (3, 3, 3)
    assert (_count(db_engine, Email), _count(db_engine, Attachment), _count(db_engine, Packet)) == counts
    assert _inbox_files(sec_settings) == files
    assert source.done == ["a.eml", "b.eml", "c.eml"] * 2


def test_run_ingest_passes_a_known_function_backed_by_the_db(
    sec_settings: Settings, db_engine: Engine
) -> None:
    source = ListSource(_three_emails()[:1])
    run_ingest(sec_settings, source, db_engine)

    assert source.known_seen is not None
    assert source.known_seen("<a@test>") is True
    assert source.known_seen("<never@test>") is False


def test_failing_email_rolls_back_only_itself(
    sec_settings: Settings, db_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_check = attachments_module.check_pdf

    def flaky_check(data: bytes, max_pages: int) -> object:
        if b"b 1" in pymupdf.open(stream=data, filetype="pdf")[0].get_text().encode():
            raise OSError("disk full")
        return real_check(data, max_pages)

    monkeypatch.setattr(attachments_module, "check_pdf", flaky_check)
    source = ListSource(_three_emails())

    summary = run_ingest(sec_settings, source, db_engine)

    assert (summary.emails_new, len(summary.failures)) == (2, 1)
    assert summary.failures[0].uid == "b.eml"
    assert "OSError: disk full" in summary.failures[0].message
    assert source.done == ["a.eml", "c.eml"]
    emails = _all(db_engine, Email)
    assert [e.message_id for e in emails] == ["<a@test>", "<c@test>"]
    # Only committed emails have files; b's folder was removed (and its id reused by c).
    expected = {e.raw_path for e in emails} | {a.path for a in _all(db_engine, Attachment)}
    assert _inbox_files(sec_settings) == expected


def test_mark_done_error_is_only_a_warning(
    sec_settings: Settings, db_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    class BrokenDone(ListSource):
        def mark_done(self, raw_email: RawEmail) -> None:
            raise OSError("cannot move")

    summary = run_ingest(sec_settings, BrokenDone(_three_emails()[:1]), db_engine)

    assert (summary.emails_new, summary.failures) == (1, [])
    assert "mark_done failed" in caplog.text


def test_inbox_dir_outside_data_dir_is_a_config_error(sec_settings: Settings, db_engine: Engine) -> None:
    paths = sec_settings.paths.model_copy(update={"inbox_dir": sec_settings.project_root / "inbox"})
    settings = sec_settings.model_copy(update={"paths": paths})
    with pytest.raises(ConfigError, match="inside paths.data_dir"):
        run_ingest(settings, ListSource([]), db_engine)


# --------------------------------------------------------------------------- simulator round trip


@pytest.mark.parametrize("zipped", [0.0, 1.0])
def test_simulator_email_ingests_to_one_matching_packet(
    dataset_settings: Settings, db_engine: Engine, zipped: float
) -> None:
    noise = dataset_settings.mail.noise.model_copy(update={"png": 1.0, "txt": 1.0, "zip": zipped})
    settings = dataset_settings.model_copy(
        update={
            "mail_user": "sim@example.com",
            "mail_to": "inbox@example.com",
            "mail": dataset_settings.mail.model_copy(update={"noise": noise}),
        }
    )
    write_rendered_dataset(settings)
    assert build_packets(settings).errors == []
    row = read_jsonl(packets_index_path(settings), PACKET_FIELDS)[0]
    pdf = (settings.paths.packets_dir / row["file"]).read_bytes()
    built = build_email(row, pdf, settings, random.Random(0))
    assert built.zipped is bool(zipped)

    run_ingest(settings, ListSource([_raw(built.message.as_bytes(), f"{row['packet_id']}.eml")]), db_engine)

    [packet] = _all(db_engine, Packet)
    assert (packet.status, packet.page_count) == (PacketStatus.RECEIVED, row["page_count"])
    with get_session(db_engine) as session:
        attachment = session.get(Attachment, packet.attachment_id)
        assert attachment is not None
        assert attachment.sha256 == row["sha256"]
        assert attachment.from_zip is bool(zipped)
    assert _count(db_engine, Attachment) == 3 + int(zipped)  # PDF (+ zip), PNG, TXT


def test_paths_are_relative_to_data_dir(sec_settings: Settings, db_engine: Engine) -> None:
    _ingest(db_engine, sec_settings, make_eml([("a.pdf", pdf_bytes(1), PDF)]))

    stored = [e.raw_path for e in _all(db_engine, Email)] + [a.path for a in _all(db_engine, Attachment)]
    stored += [p.path for p in _all(db_engine, Packet)]
    for value in stored:
        assert not Path(value).is_absolute()
        assert value.startswith("inbox/")
        assert resolve_data_path(value, sec_settings).is_file()
