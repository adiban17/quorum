"""Tests for quorum.paths: stored paths are relative to data_dir and never escape it."""

from __future__ import annotations

import pytest

from quorum.config import Settings
from quorum.paths import DataPathError, resolve_data_path, to_data_rel


def test_round_trip(sec_settings: Settings) -> None:
    path = sec_settings.paths.data_dir / "demo" / "packets" / "demo_0001.pdf"
    rel = to_data_rel(path, sec_settings)
    assert rel == "demo/packets/demo_0001.pdf"
    assert resolve_data_path(rel, sec_settings) == path.resolve()


def test_to_data_rel_rejects_outside_and_data_dir_itself(sec_settings: Settings) -> None:
    with pytest.raises(DataPathError):
        to_data_rel(sec_settings.project_root / "elsewhere.pdf", sec_settings)
    with pytest.raises(DataPathError):
        to_data_rel(sec_settings.paths.data_dir, sec_settings)


@pytest.mark.parametrize(
    "rel",
    ["/etc/passwd", "C:\\data\\x.pdf", "C:/x.pdf", "\\\\server\\share\\x.pdf", "../x.pdf", "a/../../x.pdf", "", " "],
)
def test_resolve_rejects_absolute_and_escapes(sec_settings: Settings, rel: str) -> None:
    with pytest.raises(DataPathError):
        resolve_data_path(rel, sec_settings)


def test_resolve_accepts_backslashes_inside(sec_settings: Settings) -> None:
    assert resolve_data_path("pdf\\a.pdf", sec_settings) == (sec_settings.paths.data_dir / "pdf" / "a.pdf").resolve()


def test_settings_default(sec_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("quorum.paths.get_settings", lambda: sec_settings)
    assert to_data_rel(sec_settings.paths.data_dir / "x.pdf") == "x.pdf"
    assert resolve_data_path("x.pdf") == (sec_settings.paths.data_dir / "x.pdf").resolve()
