"""SEC HTTP client; every SEC request goes through SecClient."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, get_args

import requests

from quorum.config import Settings, get_settings

logger = logging.getLogger(__name__)

Kind = Literal["registry", "submissions", "facts", "archive"]
KINDS: tuple[str, ...] = get_args(Kind)

RETRY_AFTER_CAP_SECONDS = 60.0
_RETRY_AFTER_STATUSES = frozenset({429, 503})
_ACCESSION_DIGITS = re.compile(r"[0-9]{18}")
_CIK_DIGITS = re.compile(r"[0-9]+")
_CHARSET = re.compile(r"charset\s*=\s*\"?([^\s;\"]+)", re.IGNORECASE)


# --------------------------------------------------------------------------- helpers


def pad_cik(cik: int | str) -> str:
    """Return the CIK as a 10-digit, zero-padded string ("320193" -> "0000320193")."""
    text = str(cik).strip()
    if isinstance(cik, bool) or not _CIK_DIGITS.fullmatch(text):
        raise ValueError(f"CIK must be a positive integer, got {cik!r}")
    value = int(text)
    if value <= 0 or value >= 10**10:
        raise ValueError(f"CIK must have 1 to 10 digits, got {cik!r}")
    return f"{value:010d}"


def cik_int(cik: int | str) -> int:
    """Return the CIK as an int ("0000320193" -> 320193)."""
    return int(pad_cik(cik))


def acc_nodash(accession: str) -> str:
    """Return an accession number without dashes ("0000320193-24-000123" -> "000032019324000123")."""
    text = accession.strip().replace("-", "")
    if not _ACCESSION_DIGITS.fullmatch(text):
        raise ValueError(f"Accession must be 18 digits (dashes optional), got {accession!r}")
    return text


def acc_dashed(accession: str) -> str:
    """Return an accession number in dashed form ("000032019324000123" -> "0000320193-24-000123")."""
    digits = acc_nodash(accession)
    return f"{digits[:10]}-{digits[10:12]}-{digits[12:]}"


# --------------------------------------------------------------------------- errors


class SecError(RuntimeError):
    """Any failure talking to SEC EDGAR."""


class SecHttpError(SecError):
    def __init__(self, status: int, url: str, attempts: int = 1, message: str | None = None) -> None:
        self.status = status
        self.url = url
        self.attempts = attempts
        super().__init__(message or f"SEC returned HTTP {status} for {url} after {attempts} attempt(s)")


class SecForbiddenError(SecHttpError):
    def __init__(self, url: str) -> None:
        super().__init__(
            403,
            url,
            message=(
                f"SEC returned 403 Forbidden for {url}. Check SEC_USER_AGENT in .env: SEC requires a "
                'descriptive User-Agent with a contact email, e.g. "Your Name you@example.com".'
            ),
        )


# --------------------------------------------------------------------------- rate limiting


class RateLimiter:
    """Thread-safe minimum-interval limiter: at most max_per_second calls to wait() pass per second."""

    def __init__(
        self,
        max_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_per_second <= 0:
            raise ValueError(f"max_per_second must be positive, got {max_per_second}")
        self.max_per_second = max_per_second
        self._interval = 1.0 / max_per_second
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed: float | None = None

    def wait(self) -> None:
        # Sleeping while holding the lock is deliberate: it serialises callers into evenly spaced slots.
        with self._lock:
            now = self._clock()
            if self._next_allowed is not None and now < self._next_allowed:
                self._sleep(self._next_allowed - now)
                now = self._next_allowed
            self._next_allowed = now + self._interval


class _SharedLimiter:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.limiter: RateLimiter | None = None


_SHARED = _SharedLimiter()


def shared_rate_limiter(max_per_second: float) -> RateLimiter:
    """Return the process-wide limiter, creating it on first use, so all clients share one budget."""
    with _SHARED.lock:
        if _SHARED.limiter is None:
            _SHARED.limiter = RateLimiter(max_per_second)
        elif _SHARED.limiter.max_per_second != max_per_second:
            logger.warning(
                "Shared SEC rate limiter already runs at %s req/s; ignoring requested %s req/s",
                _SHARED.limiter.max_per_second,
                max_per_second,
            )
        return _SHARED.limiter


# --------------------------------------------------------------------------- response helpers


def parse_retry_after(value: str | None) -> float | None:
    """Return a numeric Retry-After header in seconds, or None if absent, non-numeric or negative."""
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def retry_delay(response: requests.Response | None, attempt: int) -> float:
    """Seconds to wait before retry number attempt+1: Retry-After (429/503, capped) or 1/2/4s backoff."""
    if response is not None and response.status_code in _RETRY_AFTER_STATUSES:
        seconds = parse_retry_after(response.headers.get("Retry-After"))
        if seconds is not None:
            return min(seconds, RETRY_AFTER_CAP_SECONDS)
    return float(2**attempt)


def decode_body(content: bytes, content_type: str | None) -> str:
    """Decode bytes with the charset declared in Content-Type, else UTF-8 with replacement."""
    match = _CHARSET.search(content_type or "")
    if match:
        try:
            return content.decode(match.group(1), errors="replace")
        except LookupError:
            logger.debug("Unknown charset %r; falling back to utf-8", match.group(1))
    return content.decode("utf-8", errors="replace")


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- client


class SecClient:
    """Rate-limited, retrying, disk-caching HTTP client for SEC EDGAR."""

    def __init__(
        self,
        settings: Settings | None = None,
        session: requests.Session | None = None,
        rate_limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.session = session or requests.Session()
        self.session.headers.update(
            {"User-Agent": self.settings.sec_user_agent, "Accept-Encoding": "gzip, deflate"}
        )
        self.rate_limiter = rate_limiter or shared_rate_limiter(self.settings.sec.max_requests_per_second)
        self.cache_dir = self.settings.paths.sec_cache_dir
        self._sleep = sleep

    # public API ------------------------------------------------------------

    def get_json(self, url: str, kind: Kind) -> Any:
        path = self._cache_path(url, kind, ".json")
        cached = self._read_cache(path, kind)
        if cached is not None:
            try:
                return json.loads(cached)
            except ValueError:
                logger.warning("Corrupt cached JSON for %s; refetching", url)
        content = self._fetch(url).content
        data = json.loads(content)
        _write_atomic(path, content)
        return data

    def get_text(self, url: str, kind: Kind) -> str:
        path = self._cache_path(url, kind, ".txt")
        cached = self._read_cache(path, kind)
        if cached is not None:
            return cached.decode("utf-8")
        response = self._fetch(url)
        text = decode_body(response.content, response.headers.get("Content-Type"))
        _write_atomic(path, text.encode("utf-8"))
        return text

    def get_bytes(self, url: str, kind: Kind) -> bytes:
        path = self._cache_path(url, kind, ".bin")
        cached = self._read_cache(path, kind)
        if cached is not None:
            return cached
        content = self._fetch(url).content
        _write_atomic(path, content)
        return content

    # internals -------------------------------------------------------------

    def _cache_path(self, url: str, kind: str, suffix: str) -> Path:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        return self.cache_dir / f"{hashlib.sha1(url.encode('utf-8')).hexdigest()}{suffix}"

    def _ttl_seconds(self, kind: str) -> float | None:
        if kind == "archive":
            return None  # /Archives/ content is immutable
        return float(getattr(self.settings.sec.cache_ttl_hours, kind)) * 3600.0

    def _read_cache(self, path: Path, kind: str) -> bytes | None:
        try:
            age = time.time() - path.stat().st_mtime
        except FileNotFoundError:
            return None
        ttl = self._ttl_seconds(kind)
        if ttl is not None and age >= ttl:
            logger.debug("Cache expired for %s (age %.0fs)", path.name, age)
            return None
        logger.debug("Cache hit %s", path.name)
        return path.read_bytes()

    def _fetch(self, url: str) -> requests.Response:
        retries = self.settings.sec.retries
        timeout = self.settings.sec.timeout_seconds
        for attempt in range(retries + 1):
            self.rate_limiter.wait()
            logger.info("SEC GET %s", url)
            try:
                response = self.session.get(url, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt >= retries:
                    raise SecError(
                        f"SEC request failed after {attempt + 1} attempt(s): {url}: {exc}"
                    ) from exc
                delay = retry_delay(None, attempt)
                logger.warning("SEC GET %s failed (%s); retrying in %.1fs", url, exc, delay)
                self._sleep(delay)
                continue

            status = response.status_code
            if status == 403:
                raise SecForbiddenError(url)
            if status == 429 or status >= 500:
                if attempt >= retries:
                    raise SecHttpError(status, url, attempts=attempt + 1)
                delay = retry_delay(response, attempt)
                logger.warning("SEC GET %s returned %s; retrying in %.1fs", url, status, delay)
                self._sleep(delay)
                continue
            if status >= 400:
                raise SecHttpError(status, url, attempts=attempt + 1)
            return response
        raise AssertionError("unreachable")  # pragma: no cover
