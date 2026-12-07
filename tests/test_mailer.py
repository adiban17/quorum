"""Tests for quorum.simulator.mailer. No network: SMTP is a fake, eml files go to tmp_path."""

from __future__ import annotations

import email
import hashlib
import io
import json
import logging
import random
import smtplib
import zipfile
from email.message import EmailMessage
from email.policy import default as default_policy
from typing import ClassVar

import pytest
from pydantic import SecretStr

from conftest import write_rendered_dataset
from quorum.config import ConfigError, Settings
from quorum.simulator.files import DatasetError
from quorum.simulator.mailer import (
    MODE_EML,
    MODE_SMTP,
    NOTE_NAME,
    PNG_NAME,
    SUBJECTS,
    send_emails,
    sent_log_path,
)
from quorum.simulator.packets import build_packets, packets_index_path

PASSWORD = "s3cret-app-pw"


def _with(
    settings: Settings, png: float = 0.0, txt: float = 0.0, zip_: float = 0.0, **mail: object
) -> Settings:
    noise = settings.mail.noise.model_copy(update={"png": png, "txt": txt, "zip": zip_})
    return settings.model_copy(update={"mail": settings.mail.model_copy(update={"noise": noise, **mail})})


@pytest.fixture
def mail_settings(dataset_settings: Settings) -> Settings:
    settings = dataset_settings.model_copy(
        update={
            "mail_user": "sim@example.com",
            "mail_to": "inbox@example.com",
            "smtp_host": "smtp.test",
            "smtp_port": 2525,
            "mail_app_password": SecretStr(PASSWORD),
        }
    )
    write_rendered_dataset(settings)
    assert build_packets(settings).errors == []
    return _with(settings)


def _packets(settings: Settings) -> dict[str, dict]:
    rows = [json.loads(line) for line in packets_index_path(settings).read_text().splitlines()]
    return {r["packet_id"]: r for r in rows}


def _sent(settings: Settings) -> list[dict]:
    path = sent_log_path(settings)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _eml(settings: Settings, packet_id: str) -> EmailMessage:
    data = (settings.paths.eml_outbox_dir / f"{packet_id}.eml").read_bytes()
    return email.message_from_bytes(data, policy=default_policy)


def _attachments(message: EmailMessage) -> dict[str, bytes]:
    return {part.get_filename(): part.get_content() for part in message.iter_attachments()}


def _expected_order(settings: Settings, mode: str, ids: list[str]) -> list[str]:
    order = sorted(ids)
    random.Random(f"{settings.dataset.seed}:send:{mode}").shuffle(order)
    return order


# --------------------------------------------------------------------------- eml


def test_eml_attachment_matches_packet(mail_settings: Settings) -> None:
    packets = _packets(mail_settings)

    result = send_emails(mail_settings, 3, MODE_EML)

    assert (result.sent, result.zipped, result.error) == (3, 0, None)
    for row in _sent(mail_settings):
        packet = packets[row["packet_id"]]
        message = _eml(mail_settings, row["packet_id"])
        assert message["From"] == "sim@example.com" and message["To"] == "inbox@example.com"
        assert message["Message-ID"] == row["message_id"] and message["Date"]
        assert message["Subject"] in SUBJECTS
        assert 1 <= len(message.get_body(("plain",)).get_content().strip().splitlines()) <= 2
        attachments = _attachments(message)
        assert list(attachments) == [packet["attachment_name"]] == row["attachments"]
        assert hashlib.sha256(attachments[packet["attachment_name"]]).hexdigest() == packet["sha256"]
        assert row["mode"] == MODE_EML and row["zipped"] is False and row["sha256"] == packet["sha256"]


def test_zip_noise_wraps_the_pdf(mail_settings: Settings) -> None:
    settings = _with(mail_settings, zip_=1.0)
    packets = _packets(settings)

    result = send_emails(settings, 2, MODE_EML)

    assert result.zipped == 2
    for row in _sent(settings):
        packet = packets[row["packet_id"]]
        zip_name = packet["attachment_name"].removesuffix(".pdf") + ".zip"
        assert row["attachments"] == [zip_name] and row["zipped"] is True
        with zipfile.ZipFile(io.BytesIO(_attachments(_eml(settings, row["packet_id"]))[zip_name])) as archive:
            assert archive.namelist() == [packet["attachment_name"]]
            assert hashlib.sha256(archive.read(packet["attachment_name"])).hexdigest() == packet["sha256"]


def test_png_and_txt_noise(mail_settings: Settings) -> None:
    settings = _with(mail_settings, png=1.0, txt=1.0)

    send_emails(settings, 1, MODE_EML)

    (row,) = _sent(settings)
    attachments = _attachments(_eml(settings, row["packet_id"]))
    assert list(attachments)[1:] == [PNG_NAME, NOTE_NAME] == row["attachments"][1:]
    assert attachments[PNG_NAME].startswith(b"\x89PNG\r\n\x1a\n")
    assert attachments[NOTE_NAME].strip()


# --------------------------------------------------------------------------- selection


def test_choice_follows_seeded_shuffle(mail_settings: Settings) -> None:
    ids = list(_packets(mail_settings))
    expected = _expected_order(mail_settings, MODE_EML, ids)

    send_emails(mail_settings, 4, MODE_EML)

    sent_ids = [r["packet_id"] for r in _sent(mail_settings)]
    assert sent_ids == expected[:4]
    assert sent_ids != sorted(ids)[:4]
    assert len({_packets(mail_settings)[p]["kind"] for p in expected[:10]}) > 1  # kinds are mixed


def test_no_resend(mail_settings: Settings) -> None:
    total = len(_packets(mail_settings))

    send_emails(mail_settings, 2, MODE_EML)
    send_emails(mail_settings, 2, MODE_EML)
    assert len({r["packet_id"] for r in _sent(mail_settings)}) == 4

    rest = send_emails(mail_settings, 1000, MODE_EML)
    assert (rest.sent, rest.already_sent) == (total - 4, 4)
    final = send_emails(mail_settings, 5, MODE_EML)
    assert (final.sent, final.already_sent, final.matching) == (0, total, total)
    assert len(_sent(mail_settings)) == total


def test_split_and_kind_filters(mail_settings: Settings) -> None:
    packets = _packets(mail_settings)
    singles = [p for p, row in packets.items() if row["kind"] == "single"]
    tests = [p for p, row in packets.items() if row["split"] == "test"]

    send_emails(mail_settings, 2, MODE_EML, kind="single")
    send_emails(mail_settings, 3, MODE_EML, split="test")

    sent_ids = [r["packet_id"] for r in _sent(mail_settings)]
    assert sent_ids[:2] == _expected_order(mail_settings, MODE_EML, singles)[:2]
    assert (
        sent_ids[2:]
        == [p for p in _expected_order(mail_settings, MODE_EML, tests) if p not in sent_ids[:2]][:3]
    )


def test_stale_packet_file_fails_before_sending(mail_settings: Settings) -> None:
    for packet in _packets(mail_settings).values():
        (mail_settings.paths.packets_dir / packet["file"]).write_bytes(b"changed")

    with pytest.raises(DatasetError, match="does not match"):
        send_emails(mail_settings, 2, MODE_EML)
    assert _sent(mail_settings) == []


def test_missing_settings_and_packets(mail_settings: Settings, dataset_settings: Settings) -> None:
    with pytest.raises(ConfigError, match="MAIL_TO"):
        send_emails(mail_settings.model_copy(update={"mail_to": None}), 1, MODE_EML)
    with pytest.raises(ConfigError, match="MAIL_APP_PASSWORD"):
        send_emails(mail_settings.model_copy(update={"mail_app_password": None}), 1, MODE_SMTP)
    with pytest.raises(DatasetError, match="--step packets"):
        packets_index_path(mail_settings).unlink()
        send_emails(mail_settings, 1, MODE_EML)
    assert _sent(mail_settings) == []


# --------------------------------------------------------------------------- smtp


class FakeSMTP:
    instances: ClassVar[list[FakeSMTP]] = []
    fail_on_send: ClassVar[int | None] = None  # global send number (1-based) that raises
    sends: ClassVar[int] = 0

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.address = (host, port, timeout)
        self.calls: list[str] = []
        self.sent: list[EmailMessage] = []
        FakeSMTP.instances.append(self)

    def starttls(self, context: object) -> None:
        self.calls.append("starttls")

    def login(self, user: str, password: str) -> None:
        self.calls.append(f"login {user} {'ok' if password == PASSWORD else 'bad'}")

    def send_message(self, message: EmailMessage) -> None:
        FakeSMTP.sends += 1
        if FakeSMTP.sends == FakeSMTP.fail_on_send:
            raise smtplib.SMTPServerDisconnected("connection dropped")
        self.calls.append("send")
        self.sent.append(message)

    def quit(self) -> None:
        self.calls.append("quit")


@pytest.fixture
def fake_smtp() -> type[FakeSMTP]:
    FakeSMTP.instances, FakeSMTP.fail_on_send, FakeSMTP.sends = [], None, 0
    return FakeSMTP


def test_smtp_batches_and_pauses(
    mail_settings: Settings, fake_smtp: type[FakeSMTP], caplog: pytest.LogCaptureFixture
) -> None:
    settings = _with(mail_settings, batch_size=2, pause_seconds=1.5)
    sleeps: list[float] = []
    send_emails(settings, 2, MODE_EML)  # eml sends do not count as sent for smtp
    caplog.set_level(logging.DEBUG)

    result = send_emails(settings, 5, MODE_SMTP, smtp_factory=fake_smtp, sleep=sleeps.append)

    assert (result.sent, result.error) == (5, None)
    assert [c.address for c in fake_smtp.instances] == [("smtp.test", 2525, 60)] * 3
    assert [c.calls for c in fake_smtp.instances] == [
        ["starttls", "login sim@example.com ok", "send", "send", "quit"],
        ["starttls", "login sim@example.com ok", "send", "send", "quit"],
        ["starttls", "login sim@example.com ok", "send", "quit"],
    ]
    assert sleeps == [1.5] * 4
    smtp_rows = [r for r in _sent(settings) if r["mode"] == MODE_SMTP]
    assert [r["packet_id"] for r in smtp_rows] == _expected_order(
        settings, MODE_SMTP, list(_packets(settings))
    )[:5]
    assert PASSWORD not in caplog.text
    assert PASSWORD not in sent_log_path(settings).read_text()


def test_smtp_error_stops_run_and_keeps_log(mail_settings: Settings, fake_smtp: type[FakeSMTP]) -> None:
    fake_smtp.fail_on_send = 2

    result = send_emails(mail_settings, 4, MODE_SMTP, smtp_factory=fake_smtp, sleep=lambda _s: None)

    assert result.sent == 1
    assert result.error is not None and "SMTPServerDisconnected: connection dropped" in result.error
    assert len(_sent(mail_settings)) == 1
    assert fake_smtp.instances[0].calls[-1] == "quit"

    fake_smtp.fail_on_send = None
    again = send_emails(mail_settings, 4, MODE_SMTP, smtp_factory=fake_smtp, sleep=lambda _s: None)
    assert (again.sent, again.already_sent) == (4, 1)
