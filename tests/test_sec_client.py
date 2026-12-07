"""Tests for quorum.sec.client. No network: the session's get is monkeypatched."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import requests

from quorum.config import Settings
from quorum.sec import client as client_mod
from quorum.sec.client import (
    RateLimiter,
    SecClient,
    SecError,
    SecForbiddenError,
    SecHttpError,
    acc_nodash,
    cik_int,
    decode_body,
    pad_cik,
    parse_retry_after,
    retry_delay,
    shared_rate_limiter,
)

URL = "https://data.sec.gov/submissions/CIK0000320193.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"


# --------------------------------------------------------------------------- fakes


def make_response(
    status: int = 200, body: bytes = b"{}", headers: dict[str, str] | None = None
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.headers.update(headers or {})
    return response


class FakeGet:
    """Stands in for Session.get: returns queued responses (or raises queued exceptions)."""

    def __init__(self, *outcomes: requests.Response | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, float]] = []

    def __call__(self, url: str, timeout: float) -> requests.Response:
        self.calls.append((url, timeout))
        if not self.outcomes:
            raise AssertionError(f"unexpected network call to {url}")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Sleeps(list[float]):
    def __call__(self, seconds: float) -> None:
        self.append(seconds)


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


@pytest.fixture
def client(sec_settings: Settings, sleeps: Sleeps) -> SecClient:
    limiter = RateLimiter(5, sleep=lambda _s: None)
    return SecClient(settings=sec_settings, rate_limiter=limiter, sleep=sleeps)


def install(
    monkeypatch: pytest.MonkeyPatch, client: SecClient, *outcomes: requests.Response | Exception
) -> FakeGet:
    fake = FakeGet(*outcomes)
    monkeypatch.setattr(client.session, "get", fake)
    return fake


def backdate(path: Path, hours: float) -> None:
    t = time.time() - hours * 3600
    os.utime(path, (t, t))


def cache_file(client: SecClient, url: str, suffix: str) -> Path:
    return client.cache_dir / f"{hashlib.sha1(url.encode()).hexdigest()}{suffix}"


# --------------------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (320193, "0000320193"),
        ("320193", "0000320193"),
        (" 0000320193 ", "0000320193"),
        ("00000320193", "0000320193"),
    ],
)
def test_pad_cik(value: int | str, expected: str) -> None:
    assert pad_cik(value) == expected


@pytest.mark.parametrize("value", ["", "abc", "32-0193", -5, 0, "12345678901", 10**10, True])
def test_pad_cik_rejects_bad_values(value: object) -> None:
    with pytest.raises(ValueError):
        pad_cik(value)  # type: ignore[arg-type]


def test_cik_int() -> None:
    assert cik_int("0000320193") == 320193
    assert cik_int(320193) == 320193


@pytest.mark.parametrize("value", ["0000320193-24-000123", "000032019324000123", " 0000320193-24-000123 "])
def test_acc_nodash(value: str) -> None:
    assert acc_nodash(value) == "000032019324000123"


@pytest.mark.parametrize("value", ["0000320193-24-00012", "0000320193-24-00012X", ""])
def test_acc_nodash_rejects_bad_values(value: str) -> None:
    with pytest.raises(ValueError):
        acc_nodash(value)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("7", 7.0),
        (" 2.5 ", 2.5),
        ("0", 0.0),
        ("-1", None),
        ("nan", None),
        ("inf", None),
        ("Wed, 21 Oct 2026 07:28:00 GMT", None),
    ],
)
def test_parse_retry_after(header: str | None, expected: float | None) -> None:
    assert parse_retry_after(header) == expected


@pytest.mark.parametrize(
    ("status", "header", "attempt", "expected"),
    [
        (429, "7", 0, 7.0),
        (503, "120", 0, 60.0),  # capped
        (429, "Wed, 21 Oct 2026 07:28:00 GMT", 1, 2.0),  # non-numeric: backoff
        (500, "7", 2, 4.0),  # Retry-After only honoured on 429/503
        (503, None, 0, 1.0),
    ],
)
def test_retry_delay(status: int, header: str | None, attempt: int, expected: float) -> None:
    headers = {"Retry-After": header} if header is not None else {}
    assert retry_delay(make_response(status, headers=headers), attempt) == expected


def test_retry_delay_without_response_uses_backoff() -> None:
    assert [retry_delay(None, n) for n in range(3)] == [1.0, 2.0, 4.0]


@pytest.mark.parametrize(
    ("content", "content_type", "expected"),
    [
        ("café".encode("latin-1"), "text/html; charset=ISO-8859-1", "café"),
        ("café".encode(), 'text/html; charset="utf-8"', "café"),
        ("café".encode(), None, "café"),
        (b"caf\xe9", "text/html", "caf�"),  # no charset: utf-8 with replacement
        (b"caf\xe9", "text/html; charset=bogus-9", "caf�"),  # unknown charset: same fallback
    ],
)
def test_decode_body(content: bytes, content_type: str | None, expected: str) -> None:
    assert decode_body(content, content_type) == expected


# --------------------------------------------------------------------------- rate limiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_spaces_calls() -> None:
    clock = FakeClock()
    limiter = RateLimiter(5, clock=clock, sleep=clock.sleep)

    limiter.wait()
    limiter.wait()
    clock.now += 0.1
    limiter.wait()
    clock.now += 5
    limiter.wait()

    assert clock.sleeps == pytest.approx([0.2, 0.1])


def test_rate_limiter_is_thread_safe() -> None:
    clock = FakeClock()
    limiter = RateLimiter(10, clock=clock, sleep=clock.sleep)
    threads = [threading.Thread(target=limiter.wait) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert clock.now == pytest.approx(19 * 0.1)  # 20 calls, evenly spaced, none skipped


def test_rate_limiter_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0)


@pytest.fixture
def fresh_shared_limiter(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(client_mod._SHARED, "limiter", None)
    yield


@pytest.mark.usefixtures("fresh_shared_limiter")
def test_clients_share_one_process_wide_limiter(sec_settings: Settings) -> None:
    a = SecClient(settings=sec_settings)
    b = SecClient(settings=sec_settings)

    assert a.rate_limiter is b.rate_limiter
    assert a.rate_limiter is shared_rate_limiter(5)


@pytest.mark.usefixtures("fresh_shared_limiter")
def test_shared_limiter_keeps_first_rate(caplog: pytest.LogCaptureFixture) -> None:
    first = shared_rate_limiter(5)
    with caplog.at_level(logging.WARNING, logger="quorum.sec.client"):
        second = shared_rate_limiter(8)

    assert second is first
    assert second.max_per_second == 5
    assert "ignoring requested 8" in caplog.text


# --------------------------------------------------------------------------- client: setup


def test_session_headers(client: SecClient) -> None:
    assert client.session.headers["User-Agent"] == "Test User test@example.com"
    assert client.session.headers["Accept-Encoding"] == "gzip, deflate"


def test_unknown_kind_raises_before_network(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client)
    with pytest.raises(ValueError, match="kind"):
        client.get_json(URL, "bogus")  # type: ignore[arg-type]
    assert fake.calls == []


# --------------------------------------------------------------------------- client: cache


def test_get_json_second_call_is_cache_hit(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client, make_response(body=b'{"cik": "0000320193"}'))

    first = client.get_json(URL, "submissions")
    second = client.get_json(URL, "submissions")

    assert first == second == {"cik": "0000320193"}
    assert fake.calls == [(URL, 30)]
    assert cache_file(client, URL, ".json").is_file()


def test_get_text_second_call_is_cache_hit(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    body = "<p>café</p>".encode("latin-1")
    fake = install(
        monkeypatch, client, make_response(body=body, headers={"Content-Type": "text/html; charset=latin-1"})
    )

    assert client.get_text(ARCHIVE_URL, "archive") == "<p>café</p>"
    assert client.get_text(ARCHIVE_URL, "archive") == "<p>café</p>"
    assert len(fake.calls) == 1
    assert cache_file(client, ARCHIVE_URL, ".txt").is_file()


def test_get_bytes_second_call_is_cache_hit(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    body = b"<html>\xe9\x00raw</html>"
    fake = install(monkeypatch, client, make_response(body=body, headers={"Content-Type": "text/html"}))

    assert client.get_bytes(ARCHIVE_URL, "archive") == body
    assert client.get_bytes(ARCHIVE_URL, "archive") == body
    assert len(fake.calls) == 1
    assert cache_file(client, ARCHIVE_URL, ".bin").read_bytes() == body


def test_expired_ttl_refetches(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client, make_response(body=b'{"v": 1}'), make_response(body=b'{"v": 2}'))

    assert client.get_json(URL, "submissions") == {"v": 1}
    backdate(cache_file(client, URL, ".json"), hours=25)  # submissions TTL is 24h

    assert client.get_json(URL, "submissions") == {"v": 2}
    assert len(fake.calls) == 2


def test_unexpired_ttl_is_still_a_hit(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client, make_response(body=b'{"v": 1}'))

    client.get_json(URL, "submissions")
    backdate(cache_file(client, URL, ".json"), hours=23)

    assert client.get_json(URL, "submissions") == {"v": 1}
    assert len(fake.calls) == 1


def test_archive_never_expires(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client, make_response(body=b"filing"))

    client.get_bytes(ARCHIVE_URL, "archive")
    backdate(cache_file(client, ARCHIVE_URL, ".bin"), hours=24 * 365 * 10)

    assert client.get_bytes(ARCHIVE_URL, "archive") == b"filing"
    assert len(fake.calls) == 1


def test_corrupt_json_cache_refetches(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client, make_response(body=b'{"v": 1}'))
    path = cache_file(client, URL, ".json")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{not json")

    assert client.get_json(URL, "submissions") == {"v": 1}
    assert len(fake.calls) == 1
    assert path.read_bytes() == b'{"v": 1}'


def test_network_calls_logged_at_info_but_cache_hits_are_not(
    client: SecClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install(monkeypatch, client, make_response(body=b"{}"))
    with caplog.at_level(logging.INFO, logger="quorum.sec.client"):
        client.get_json(URL, "facts")
        client.get_json(URL, "facts")

    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert info == [f"SEC GET {URL}"]


# --------------------------------------------------------------------------- client: retries and errors


def test_429_then_200_retries_and_succeeds(
    client: SecClient, monkeypatch: pytest.MonkeyPatch, sleeps: Sleeps
) -> None:
    fake = install(monkeypatch, client, make_response(429), make_response(body=b'{"ok": true}'))

    assert client.get_json(URL, "facts") == {"ok": True}
    assert len(fake.calls) == 2
    assert sleeps == [1.0]


def test_retry_after_header_is_honoured(
    client: SecClient, monkeypatch: pytest.MonkeyPatch, sleeps: Sleeps
) -> None:
    install(
        monkeypatch,
        client,
        make_response(429, headers={"Retry-After": "7"}),
        make_response(503, headers={"Retry-After": "300"}),
        make_response(body=b"{}"),
    )

    client.get_json(URL, "facts")

    assert sleeps == [7.0, 60.0]  # second one capped at 60s


def test_persistent_5xx_gives_up_after_retries(
    client: SecClient, monkeypatch: pytest.MonkeyPatch, sleeps: Sleeps
) -> None:
    fake = install(monkeypatch, client, *(make_response(502) for _ in range(4)))

    with pytest.raises(SecHttpError) as exc_info:
        client.get_json(URL, "facts")

    assert exc_info.value.status == 502
    assert exc_info.value.attempts == 4
    assert len(fake.calls) == 4  # retries: 3 means 3 retries after the first attempt
    assert sleeps == [1.0, 2.0, 4.0]
    assert not cache_file(client, URL, ".json").exists()


def test_connection_error_is_retried(
    client: SecClient, monkeypatch: pytest.MonkeyPatch, sleeps: Sleeps
) -> None:
    install(
        monkeypatch,
        client,
        requests.ConnectionError("reset"),
        requests.Timeout("slow"),
        make_response(body=b"{}"),
    )

    assert client.get_json(URL, "facts") == {}
    assert sleeps == [1.0, 2.0]


def test_connection_errors_give_up_after_retries(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, client, *(requests.ConnectionError("down") for _ in range(4)))

    with pytest.raises(SecError, match="after 4 attempt"):
        client.get_json(URL, "facts")


def test_403_raises_clear_error_without_retry(
    client: SecClient, monkeypatch: pytest.MonkeyPatch, sleeps: Sleeps
) -> None:
    fake = install(monkeypatch, client, make_response(403))

    with pytest.raises(SecForbiddenError, match="SEC_USER_AGENT"):
        client.get_json(URL, "submissions")

    assert len(fake.calls) == 1
    assert sleeps == []
    assert not cache_file(client, URL, ".json").exists()


def test_404_raises_without_retry(client: SecClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, client, make_response(404))

    with pytest.raises(SecHttpError) as exc_info:
        client.get_text(ARCHIVE_URL, "archive")

    assert exc_info.value.status == 404
    assert len(fake.calls) == 1
