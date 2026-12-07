"""Tests for quorum.logging_setup."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

from quorum.logging_setup import ConsoleFilter, setup_logging


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def _quorum_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if getattr(h, "_quorum_handler", False)]


def test_setup_logging_writes_rotating_file(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path / "logs")

    logging.getLogger("quorum.sec.client").info("SEC GET https://example.test")
    for handler in _quorum_handlers():
        handler.flush()

    assert log_file == tmp_path / "logs" / "quorum.log"
    assert "SEC GET https://example.test" in log_file.read_text()
    assert any(isinstance(h, RotatingFileHandler) for h in _quorum_handlers())


def test_setup_logging_is_idempotent(tmp_path: Path) -> None:
    setup_logging(tmp_path)
    setup_logging(tmp_path)

    assert len(_quorum_handlers()) == 2  # one file, one console


def _record(name: str, level: int) -> logging.LogRecord:
    return logging.LogRecord(name, level, __file__, 1, "msg", None, None)


@pytest.mark.parametrize(
    ("name", "level", "shown"),
    [
        ("quorum.cli", logging.INFO, True),
        ("quorum.sec.client", logging.INFO, False),
        ("quorum.sec.client", logging.WARNING, True),
        ("quorum.client", logging.INFO, False),  # prefix match must be on a dotted boundary
        ("urllib3", logging.ERROR, True),
    ],
)
def test_console_filter(name: str, level: int, shown: bool) -> None:
    assert ConsoleFilter().filter(_record(name, level)) is shown
