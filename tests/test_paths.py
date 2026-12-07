"""Tests for quorum.paths: database paths stored relative to data_dir."""

from __future__ import annotations

import pytest

from quorum.config import Settings
from quorum.paths import DataPathError, resolve_data_path, to_data_rel


def test_round_trip(sec_settings: Settings) -> None:
    path = sec_settings.paths.data_dir / "inbox" / "12" / "1_scan0001.pdf"

    rel = to_data_rel(path, sec_settings)

    assert rel == "inbox/12/1_scan0001.pdf"
    assert resolve_data_path(rel, sec_settings) == path.resolve()


def test_to_data_rel_rejects_paths_outside_data_dir(sec_settings: Settings) -> None:
    with pytest.raises(DataPathError, match="not inside"):
        to_data_rel(sec_settings.project_root / "elsewhere.pdf", sec_settings)
    with pytest.raises(DataPathError, match="data folder itself"):
        to_data_rel(sec_settings.paths.data_dir, sec_settings)


@pytest.mark.parametrize(
    "stored",
    [
        "",
        "/etc/passwd",
        "\\\\server\\share\\x.pdf",
        "C:\\x.pdf",
        "c:x.pdf",
        "../x.pdf",
        "inbox/../../x.pdf",
        ".",
    ],
)
def test_resolve_rejects_absolute_or_escaping_values(sec_settings: Settings, stored: str) -> None:
    with pytest.raises(DataPathError):
        resolve_data_path(stored, sec_settings)


def test_resolve_allows_dotdot_that_stays_inside(sec_settings: Settings) -> None:
    resolved = resolve_data_path("inbox/../inbox/1/raw.eml", sec_settings)
    assert resolved == (sec_settings.paths.data_dir / "inbox" / "1" / "raw.eml").resolve()


def test_defaults_to_process_settings(sec_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("quorum.paths.get_settings", lambda: sec_settings)
    assert to_data_rel(sec_settings.paths.data_dir / "a.pdf") == "a.pdf"
    assert resolve_data_path("a.pdf") == (sec_settings.paths.data_dir / "a.pdf").resolve()
