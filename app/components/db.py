"""Database and settings access for the UI: one cached engine per database path."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from quorum.config import ConfigError, Settings, get_settings
from quorum.db.session import get_session, make_engine
from quorum.paths import DataPathError, resolve_data_path

UI_DB_ENV = "QUORUM_UI_DB"
ANALYSTS_CSV = Path("config/analysts.csv")  # under settings.project_root
ANALYST_COLUMNS = ["id", "name", "sector", "role", "capacity"]


def settings_or_stop() -> Settings:
    """Settings, or an error message and st.stop() when .env / settings.yaml are unusable."""
    try:
        return get_settings()
    except ConfigError as exc:
        st.error(f"Settings problem: {exc}")
        st.stop()
        raise  # unreachable; st.stop() raises


def ui_db_path() -> Path:
    """QUORUM_UI_DB if set, else settings.paths.db_path."""
    override = os.environ.get(UI_DB_ENV, "").strip()
    return Path(override).expanduser() if override else settings_or_stop().paths.db_path


@st.cache_resource(show_spinner=False)
def _engine(path: str) -> Engine:
    return make_engine(Path(path))


def get_engine() -> Engine:
    """The cached engine; a missing database file stops the page instead of creating an empty one."""
    path = ui_db_path()
    if not path.is_file():
        st.error(f"Database not found: {path}")
        st.stop()
    return _engine(str(path))


def dispose_engine() -> None:
    """Close the cached engine's connections and forget it (before the database file is replaced)."""
    path = ui_db_path()
    if path.is_file():
        _engine(str(path)).dispose()
    _engine.clear()


@contextmanager
def session() -> Iterator[Session]:
    """A Session on the UI database that commits on success."""
    with get_session(get_engine()) as db:
        yield db


def data_file(rel: str | None) -> Path | None:
    """A stored data path as an existing absolute Path, or None (shown as a warning) if unusable."""
    if not rel:
        return None
    try:
        path = resolve_data_path(rel, settings_or_stop())
    except DataPathError as exc:
        st.warning(str(exc))
        return None
    if not path.is_file():
        st.warning(f"File not found: {rel}")
        return None
    return path


@st.cache_data(show_spinner=False)
def read_analysts(path: str) -> pd.DataFrame:
    if not Path(path).is_file():
        return pd.DataFrame(columns=ANALYST_COLUMNS)
    with open(path, encoding="utf-8", newline="") as fh:
        return pd.DataFrame(list(csv.DictReader(fh)), columns=ANALYST_COLUMNS)


def load_analysts() -> pd.DataFrame:
    """config/analysts.csv as a DataFrame (empty with the right columns if missing)."""
    return read_analysts(str(settings_or_stop().project_root / ANALYSTS_CSV))
