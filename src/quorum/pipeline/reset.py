"""Clear the pipeline's working data for a fresh demo, keeping SEC reference data and the analysts file."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine, delete

from quorum.config import ConfigError, Settings
from quorum.db.models import (
    Assignment,
    Attachment,
    Base,
    Document,
    Email,
    Extraction,
    FieldCheck,
    Packet,
    PipelineEvent,
    Reconciliation,
    StatementPage,
)
from quorum.db.session import get_session, init_db

logger = logging.getLogger(__name__)

# Child to parent. companies, sec_filings and xbrl_facts are kept; analysts live in config/analysts.csv.
PIPELINE_TABLES: tuple[type[Base], ...] = (
    PipelineEvent,
    Assignment,
    FieldCheck,
    Reconciliation,
    Extraction,
    StatementPage,
    Document,
    Packet,
    Attachment,
    Email,
)


@dataclass
class ResetResult:
    rows: dict[str, int] = field(default_factory=dict)  # table name -> rows deleted
    files: dict[str, int] = field(default_factory=dict)  # folder -> files removed


def _working_dir(path: Path, name: str, settings: Settings) -> Path:
    data_dir = settings.paths.data_dir.resolve()
    resolved = path.resolve()
    if resolved == data_dir or not resolved.is_relative_to(data_dir):
        raise ConfigError(f"paths.{name} ({resolved}) must be a folder inside paths.data_dir ({data_dir})")
    return resolved


def _empty_dir(path: Path) -> int:
    """Remove everything inside path (the folder itself stays); returns the number of files removed."""
    if not path.is_dir():
        return 0
    removed = 0
    for child in path.iterdir():
        if child.is_dir() and not child.is_symlink():
            removed += sum(1 for p in child.rglob("*") if not p.is_dir())
            shutil.rmtree(child)
        else:
            removed += 1
            child.unlink()
    return removed


def reset_pipeline(settings: Settings, engine: Engine) -> ResetResult:
    """Delete every pipeline row (emails ... pipeline_events, human extractions and decisions included) in one
    transaction, then empty inbox_dir and processed_dir. Both folders are checked to be inside data_dir first."""
    folders = {
        "inbox_dir": _working_dir(settings.paths.inbox_dir, "inbox_dir", settings),
        "processed_dir": _working_dir(settings.paths.processed_dir, "processed_dir", settings),
    }
    init_db(engine)
    result = ResetResult()
    with get_session(engine) as session:
        for model in PIPELINE_TABLES:
            deleted = session.execute(delete(model))
            result.rows[model.__tablename__] = deleted.rowcount or 0  # type: ignore[attr-defined]
    for name, path in folders.items():
        result.files[name] = _empty_dir(path)
    logger.info("reset-demo: rows %s, files %s", result.rows, result.files)
    return result
