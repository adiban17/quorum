"""File paths stored in the database: POSIX strings relative to settings.paths.data_dir.

Every phase that stores a file path in the database writes it with to_data_rel and opens it with
resolve_data_path, so one resolver opens any stored file and moving the data folder breaks nothing.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from quorum.config import Settings, get_settings

_DRIVE = re.compile(r"^[A-Za-z]:")


class DataPathError(ValueError):
    """A path is outside data_dir, or a stored path is absolute or escapes data_dir."""


def _data_dir(settings: Settings | None) -> Path:
    return (settings or get_settings()).paths.data_dir.resolve()


def to_data_rel(path: Path, settings: Settings | None = None) -> str:
    """The path relative to data_dir as a POSIX string, e.g. "inbox/12/1_scan0001.pdf"."""
    data_dir = _data_dir(settings)
    try:
        relative = Path(path).resolve().relative_to(data_dir)
    except ValueError as exc:
        raise DataPathError(f"{path} is not inside the data folder {data_dir}") from exc
    if not relative.parts:
        raise DataPathError(f"{path} is the data folder itself, not a file inside it")
    return relative.as_posix()


def resolve_data_path(rel: str, settings: Settings | None = None) -> Path:
    """The absolute path of a stored data_dir-relative path. Raises DataPathError if it is absolute or
    resolves outside data_dir."""
    data_dir = _data_dir(settings)
    if (
        not rel
        or PurePosixPath(rel).is_absolute()
        or PureWindowsPath(rel).is_absolute()
        or rel.startswith("\\")
        or _DRIVE.match(rel)
    ):
        raise DataPathError(f"Stored path {rel!r} must be relative to the data folder")
    resolved = (data_dir / rel).resolve()
    if resolved == data_dir or not resolved.is_relative_to(data_dir):
        raise DataPathError(f"Stored path {rel!r} escapes the data folder {data_dir}")
    return resolved
