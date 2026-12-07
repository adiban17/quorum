"""Tests for quorum.ingest.sources. No network: IMAP is a fake class, .eml files live in tmp_path."""

from __future__ import annotations

import imaplib
import logging
from datetime import date
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, func, select

from conftest import make_eml, pdf_bytes
from quorum.config import ConfigError, Settings
from quorum.db.models import Email
from quorum.db.session import get_session
from quorum.db.status import EmailSource
from quorum.ingest import run as run_module
from quorum.ingest.run import run_ingest
from quorum.ingest.sources import (
    FETCH_BODY,
    FETCH_MESSAGE_ID,
    EmlFolderSource,
    ImapError,
    ImapSource,
    RawEmail,
    imap_date,
)

PASSWORD = "imap-app-pw-123"
TODAY = date(2026, 12, 7)


@pytest.fixture
def imap_settings(sec_settings: Settings) -> Settings:
    return sec_settings.model_copy(
        update={
            "imap_host": "imap.test",
            "mail_user": "me@example.com",
            "mail_app_password": SecretStr(PASSWORD),
            "mail_label": "quorum",
        }
    )


def _headers_only(raw: bytes) -> bytes:
    lines = [
        line for line in raw.split(b"\r\n\r\n", 1)[0].split(b"\n") if line.lower().startswith(b"message-id:")
    ]
    return b"\r\n".join(line.rstrip(b"\r") for line in lines) + b"\r\n\r\n"


class FakeImap:
    """Records every call; serves `messages` (uid -> raw bytes) like Gmail's IMAP."""

    def __init__(self, host: str, messages: dict[str, bytes], select_status: str = "OK") -> None:
        self.host = host
        self.messages = messages
        self.select_status = select_status
        self.calls: list[tuple[Any, ...]] = []

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        self.calls.append(("login", user, password))
        return "OK", [b"Logged in"]

    def select(self, mailbox: str, readonly: bool = False) -> tuple[str, list[bytes]]:
        self.calls.append(("select", mailbox, readonly))
        return self.select_status, [str(len(self.messages)).encode()]

    def uid(self, command: str, *args: str) -> tuple[str, list[Any]]:
        self.calls.append(("uid", command, *args))
        if command == "SEARCH":
            return "OK", [" ".join(self.messages).encode()]
        uid, what = args
        raw = self.messages[uid]
        body = _headers_only(raw) if what == FETCH_MESSAGE_ID else raw
        return "OK", [(f"1 (UID {uid} BODY[] {{{len(body)}}}".encode(), body), b")"]

    def logout(self) -> tuple[str, list[bytes]]:
        self.calls.append(("logout",))
        return "BYE", [b""]

    def fetches(self) -> list[tuple[str, str]]:
        return [(c[2], c[3]) for c in self.calls if c[:2] == ("uid", "FETCH")]


def _factory(fake: FakeImap) -> Any:
    def make(host: str) -> FakeImap:
        fake.host = host
        return fake

    return make


def _messages() -> dict[str, bytes]:
    return {
        "11": make_eml([("a.pdf", pdf_bytes(1, "a"), "application/pdf")], message_id="<old@test>"),
        "12": make_eml([("b.pdf", pdf_bytes(1, "b"), "application/pdf")], message_id="<new@test>"),
        "13": make_eml([("c.pdf", pdf_bytes(1, "c"), "application/pdf")], message_id=None),
    }


# --------------------------------------------------------------------------- ImapSource


def test_imap_selects_label_readonly_peeks_and_searches_since(
    imap_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeImap("", _messages())
    source = ImapSource(imap_settings, imap_factory=_factory(fake), today=TODAY)

    with caplog.at_level(logging.DEBUG):
        emails = source.fetch_new()

    assert fake.host == "imap.test"
    assert fake.calls[0] == ("login", "me@example.com", PASSWORD)
    assert fake.calls[1] == ("select", '"quorum"', True)
    assert fake.calls[2] == ("uid", "SEARCH", "SINCE", "23-Nov-2026")  # 14 days before TODAY
    assert fake.fetches() == [("11", FETCH_BODY), ("12", FETCH_BODY), ("13", FETCH_BODY)]
    assert FETCH_BODY == "(BODY.PEEK[])"
    assert fake.calls[-1] == ("logout",)
    assert [(e.uid, e.source) for e in emails] == [
        ("11", EmailSource.IMAP),
        ("12", EmailSource.IMAP),
        ("13", EmailSource.IMAP),
    ]
    assert emails[0].raw == fake.messages["11"]
    assert PASSWORD not in caplog.text
    assert "label 'quorum'" in caplog.text


def test_imap_since_days_override(imap_settings: Settings) -> None:
    fake = FakeImap("", {})
    ImapSource(imap_settings, since_days=0, imap_factory=_factory(fake), today=TODAY).fetch_new()
    assert ("uid", "SEARCH", "SINCE", "07-Dec-2026") in fake.calls


def test_imap_known_message_ids_get_only_the_header_fetch(imap_settings: Settings) -> None:
    fake = FakeImap("", _messages())
    source = ImapSource(imap_settings, imap_factory=_factory(fake), today=TODAY)

    emails = source.fetch_new(known=lambda message_id: message_id == "<old@test>")

    assert fake.fetches() == [
        ("11", FETCH_MESSAGE_ID),  # known: never downloaded
        ("12", FETCH_MESSAGE_ID),
        ("12", FETCH_BODY),
        ("13", FETCH_MESSAGE_ID),  # no Message-ID header: always fetched in full
        ("13", FETCH_BODY),
    ]
    assert FETCH_MESSAGE_ID == "(BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)])"
    assert [e.uid for e in emails] == ["12", "13"]


def test_run_ingest_known_skips_imap_downloads_on_the_second_run(
    imap_settings: Settings, db_engine: Engine
) -> None:
    messages = _messages()
    del messages["13"]
    first_fake, second_fake = FakeImap("", messages), FakeImap("", messages)

    first = run_ingest(imap_settings, ImapSource(imap_settings, imap_factory=_factory(first_fake)), db_engine)
    second = run_ingest(
        imap_settings, ImapSource(imap_settings, imap_factory=_factory(second_fake)), db_engine
    )

    assert (first.emails_new, second.emails_seen, second.emails_new) == (2, 0, 0)
    assert all(what == FETCH_MESSAGE_ID for _uid, what in second_fake.fetches())
    with get_session(db_engine) as session:
        sources = set(session.scalars(select(Email.source)))
        assert sources == {EmailSource.IMAP}
        assert session.scalar(select(func.count()).select_from(Email)) == 2


def test_imap_failed_select_raises_and_logs_out(imap_settings: Settings) -> None:
    fake = FakeImap("", _messages(), select_status="NO")
    with pytest.raises(ImapError, match="select label 'quorum'"):
        ImapSource(imap_settings, imap_factory=_factory(fake), today=TODAY).fetch_new()
    assert fake.calls[-1] == ("logout",)


def test_imap_login_failure_hides_password(imap_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    class BadLogin(FakeImap):
        def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
            raise imaplib.IMAP4.error("[AUTHENTICATIONFAILED] Invalid credentials")

    fake = BadLogin("", {})
    with caplog.at_level(logging.DEBUG), pytest.raises(ImapError) as info:
        ImapSource(imap_settings, imap_factory=_factory(fake), today=TODAY).fetch_new()
    assert "login as me@example.com failed" in str(info.value)
    assert PASSWORD not in str(info.value) and PASSWORD not in caplog.text
    assert fake.calls[-1] == ("logout",)


def test_imap_connection_error_is_an_imap_error(imap_settings: Settings) -> None:
    def refuse(host: str) -> Any:
        raise ConnectionRefusedError("refused")

    with pytest.raises(ImapError, match="Cannot connect to imap.test"):
        ImapSource(imap_settings, imap_factory=refuse).fetch_new()


def test_imap_label_is_quoted_and_escaped(imap_settings: Settings) -> None:
    fake = FakeImap("", {})
    settings = imap_settings.model_copy(update={"mail_label": 'Quorum "In"\\box'})
    ImapSource(settings, imap_factory=_factory(fake), today=TODAY).fetch_new()
    assert fake.calls[1] == ("select", '"Quorum \\"In\\"\\\\box"', True)


def test_imap_needs_host_user_and_password(sec_settings: Settings) -> None:
    with pytest.raises(ConfigError, match="IMAP_HOST, MAIL_USER, MAIL_APP_PASSWORD"):
        ImapSource(sec_settings)


def test_imap_mark_done_does_nothing(imap_settings: Settings) -> None:
    source = ImapSource(imap_settings, imap_factory=_factory(FakeImap("", {})))
    assert source.mark_done(RawEmail("1", b"", EmailSource.IMAP)) is None


@pytest.mark.parametrize(
    ("day", "text"),
    [
        (date(2026, 1, 5), "05-Jan-2026"),
        (date(2025, 12, 31), "31-Dec-2025"),
        (date(2026, 5, 9), "09-May-2026"),
    ],
)
def test_imap_date(day: date, text: str) -> None:
    assert imap_date(day) == text


# --------------------------------------------------------------------------- EmlFolderSource


def test_eml_folder_lists_sorted_eml_files_only(sec_settings: Settings) -> None:
    outbox = sec_settings.paths.eml_outbox_dir
    (outbox / "done").mkdir(parents=True)
    (outbox / "b.eml").write_bytes(b"B")
    (outbox / "a.eml").write_bytes(b"A")
    (outbox / "notes.txt").write_bytes(b"x")
    (outbox / "done" / "old.eml").write_bytes(b"old")

    emails = EmlFolderSource(sec_settings).fetch_new(known=lambda _mid: True)  # known is ignored

    assert [(e.uid, e.raw, e.source) for e in emails] == [
        ("a.eml", b"A", EmailSource.EML),
        ("b.eml", b"B", EmailSource.EML),
    ]


def test_eml_folder_missing_is_empty(sec_settings: Settings) -> None:
    assert EmlFolderSource(sec_settings).fetch_new() == []


def test_eml_files_move_to_done_only_after_commit(
    sec_settings: Settings, db_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    outbox = sec_settings.paths.eml_outbox_dir
    outbox.mkdir(parents=True)
    (outbox / "good.eml").write_bytes(
        make_eml([("a.pdf", pdf_bytes(1), "application/pdf")], message_id="<g@t>")
    )
    (outbox / "bad.eml").write_bytes(
        make_eml([("b.pdf", pdf_bytes(2), "application/pdf")], message_id="<b@t>")
    )
    real_ingest = run_module.ingest_email

    def failing_ingest(session: Any, raw_email: RawEmail, settings: Settings) -> Any:
        result = real_ingest(session, raw_email, settings)
        if raw_email.uid == "bad.eml":
            raise RuntimeError("simulated failure before commit")
        return result

    monkeypatch.setattr(run_module, "ingest_email", failing_ingest)
    summary = run_ingest(sec_settings, EmlFolderSource(sec_settings), db_engine)

    assert [f.uid for f in summary.failures] == ["bad.eml"]
    assert (outbox / "bad.eml").exists()
    assert not (outbox / "good.eml").exists()
    assert (outbox / "done" / "good.eml").exists()
    with get_session(db_engine) as session:
        assert list(session.scalars(select(Email.message_id))) == ["<g@t>"]

    monkeypatch.setattr(run_module, "ingest_email", real_ingest)
    retry = run_ingest(sec_settings, EmlFolderSource(sec_settings), db_engine)

    assert (retry.emails_seen, retry.emails_new, retry.failures) == (1, 1, [])
    assert sorted(p.name for p in (outbox / "done").iterdir()) == ["bad.eml", "good.eml"]


def test_duplicate_eml_is_still_moved_to_done(sec_settings: Settings, db_engine: Engine) -> None:
    outbox = sec_settings.paths.eml_outbox_dir
    outbox.mkdir(parents=True)
    data = make_eml([("a.pdf", pdf_bytes(1), "application/pdf")])
    (outbox / "one.eml").write_bytes(data)
    run_ingest(sec_settings, EmlFolderSource(sec_settings), db_engine)
    (outbox / "copy.eml").write_bytes(data)

    summary = run_ingest(sec_settings, EmlFolderSource(sec_settings), db_engine)

    assert (summary.emails_duplicate, summary.emails_new) == (1, 0)
    assert (outbox / "done" / "copy.eml").exists()
