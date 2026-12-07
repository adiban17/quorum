"""Shared fixtures: keep tests isolated from the developer's real .env and environment."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import requests
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from quorum.config import PROJECT_ROOT, Settings, get_settings
from quorum.db.session import get_engine, get_session, init_db, make_engine
from quorum.sec.client import RateLimiter, SecClient

FIXTURES = Path(__file__).parent / "fixtures"

ENV_KEYS = (
    "SEC_USER_AGENT",
    "IMAP_HOST",
    "SMTP_HOST",
    "SMTP_PORT",
    "MAIL_USER",
    "MAIL_APP_PASSWORD",
    "MAIL_TO",
    "MAIL_LABEL",
    "LLM_PROVIDER",
    "LLM_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    get_engine.cache_clear()
    yield
    get_settings.cache_clear()
    get_engine.cache_clear()


@pytest.fixture
def sec_settings(tmp_path: Path) -> Settings:
    """Settings built in memory with every path under tmp_path; reads no .env or YAML file."""
    return Settings(
        sec_user_agent="Test User test@example.com",
        project_root=tmp_path,
        paths={
            "data_dir": "data",
            "db_path": "data/quorum.db",
            "sec_cache_dir": "data/sec_cache",
            "field_concepts": PROJECT_ROOT / "config" / "field_concepts.yaml",
        },
        sec={
            "max_requests_per_second": 5,
            "timeout_seconds": 30,
            "retries": 3,
            "cache_ttl_hours": {"registry": 168, "submissions": 24, "facts": 24},
            "keep_forms": ["10-K", "10-K/A", "10-Q", "10-Q/A", "8-K"],
        },
    )


@pytest.fixture
def db_engine(tmp_path: Path) -> Iterator[Engine]:
    engine = make_engine(tmp_path / "db" / "quorum.db")
    init_db(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    with get_session(db_engine) as session:
        yield session


class RoutedGet:
    """Stands in for requests.Session.get: serves fixture files by URL, 404 for anything else."""

    def __init__(self) -> None:
        self.routes: dict[str, bytes] = {}
        self.calls: list[str] = []

    def add(self, url: str, fixture_name: str) -> None:
        self.routes[url] = (FIXTURES / fixture_name).read_bytes()

    def add_bytes(self, url: str, body: bytes) -> None:
        self.routes[url] = body

    def __call__(self, url: str, timeout: float) -> requests.Response:
        self.calls.append(url)
        response = requests.Response()
        body = self.routes.get(url)
        response.status_code = 200 if body is not None else 404
        response._content = body or b""
        response.url = url
        return response


@pytest.fixture
def routed_get() -> RoutedGet:
    return RoutedGet()


@pytest.fixture
def sec_client(sec_settings: Settings, routed_get: RoutedGet, monkeypatch: pytest.MonkeyPatch) -> SecClient:
    """A real SecClient (cache, retries) whose network layer is routed_get; never sleeps."""
    client = SecClient(
        settings=sec_settings,
        rate_limiter=RateLimiter(1000, sleep=lambda _s: None),
        sleep=lambda _s: None,
    )
    monkeypatch.setattr(client.session, "get", routed_get)
    return client
