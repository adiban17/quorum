"""Logging configuration for Quorum."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from quorum.config import get_settings

LOG_FILE_NAME = "quorum.log"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 5
CONSOLE_INFO_LOGGERS = ("quorum.cli",)

_QUORUM_HANDLER = "_quorum_handler"


class ConsoleFilter(logging.Filter):
    """Pass WARNING+ from everywhere, but INFO only from the CLI (progress and summary lines)."""

    def __init__(self, info_loggers: tuple[str, ...] = CONSOLE_INFO_LOGGERS) -> None:
        super().__init__()
        self.info_loggers = info_loggers

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        return any(record.name == name or record.name.startswith(f"{name}.") for name in self.info_loggers)


def setup_logging(log_dir: Path | None = None, level: int = logging.INFO) -> Path:
    """Log INFO+ to a rotating logs/quorum.log and a filtered console. Safe to call more than once.

    Returns the log file path.
    """
    log_dir = log_dir if log_dir is not None else get_settings().paths.logs_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / LOG_FILE_NAME
    formatter = logging.Formatter(LOG_FORMAT)

    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, _QUORUM_HANDLER, False)]:
        root.removeHandler(handler)
        handler.close()

    file_handler = RotatingFileHandler(
        log_file, maxBytes=MAX_LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(ConsoleFilter())

    for handler in (file_handler, console_handler):
        setattr(handler, _QUORUM_HANDLER, True)
        root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return log_file
