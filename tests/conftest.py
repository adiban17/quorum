"""Shared fixtures: keep tests isolated from the developer's real .env and environment."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from quorum.config import Settings, get_settings
from quorum.db.session import get_engine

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
        paths={"data_dir": "data", "db_path": "data/quorum.db", "sec_cache_dir": "data/sec_cache"},
        sec={
            "max_requests_per_second": 5,
            "timeout_seconds": 30,
            "retries": 3,
            "cache_ttl_hours": {"registry": 168, "submissions": 24, "facts": 24},
            "keep_forms": ["10-K", "10-Q", "8-K"],
        },
    )
