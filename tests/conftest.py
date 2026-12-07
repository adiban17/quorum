"""Shared fixtures: keep tests isolated from the developer's real .env and environment."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from quorum.config import get_settings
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
