"""Paths stored in the database are POSIX strings relative to settings.paths.data_dir."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

from quorum.config import Settings, get_settings


class DataPathError(ValueError):
    """A path is outside settings.paths.data_dir, or a stored path is absolute or escapes it."""


def to_data_rel(path: Path | str, settings: Settings | None = None) -> str:
    """Return path as a POSIX string relative to data_dir. Raises DataPathError if it is outside data_dir."""
    data_dir = (settings or get_settings()).paths.data_dir.resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(data_dir)
    except ValueError as exc:
        raise DataPathError(f"{path} is outside the data directory {data_dir}") from exc
    if not relative.parts:
        raise DataPathError(f"{path} is the data directory itself, not a file in it")
    return relative.as_posix()


def resolve_data_path(rel: str, settings: Settings | None = None) -> Path:
    """Turn a stored relative path into an absolute Path under data_dir.

    Rejects absolute paths (POSIX or Windows, including drive letters and UNC) and anything that resolves
    outside data_dir.
    """
    if not rel or not str(rel).strip():
        raise DataPathError("empty data path")
    text = str(rel)
    windows = PureWindowsPath(text)
    if PurePosixPath(text).is_absolute() or windows.drive or windows.root:
        raise DataPathError(f"{rel!r} must be relative to the data directory")
    data_dir = (settings or get_settings()).paths.data_dir.resolve()
    resolved = (data_dir / PurePosixPath(text.replace("\\", "/"))).resolve()
    if data_dir not in resolved.parents:
        raise DataPathError(f"{rel!r} resolves outside the data directory {data_dir}")
    return resolved
