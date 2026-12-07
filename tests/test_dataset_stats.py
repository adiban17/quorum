"""Tests for quorum.eval.dataset_stats."""

from __future__ import annotations

import json

import pytest

from conftest import write_rendered_dataset
from quorum.config import Settings
from quorum.eval.dataset_stats import compute_stats, format_stats
from quorum.simulator.files import DatasetError
from quorum.simulator.packets import build_packets, manifest_path


@pytest.fixture
def built(dataset_settings: Settings) -> list[dict]:
    write_rendered_dataset(dataset_settings)
    build_packets(dataset_settings)
    return [json.loads(line) for line in manifest_path(dataset_settings).read_text().splitlines()]


def test_compute_stats(built: list[dict], dataset_settings: Settings) -> None:
    stats = compute_stats(dataset_settings)

    assert stats.packets == len(built) == 19
    assert sum(stats.by_kind_split.values()) == 19
    assert stats.by_kind_split[("full", "train")] == 8  # 4 train companies x (10-K + 10-Q)
    assert stats.by_kind_split[("full", "test")] == 4
    assert stats.total_pages == sum(e["page_count"] for e in built)
    assert stats.max_size_mb == max(e["size_mb"] for e in built)
    assert stats.docs_by_type["10-K"] == 6
    assert stats.docs_by_type["EX-31"] == 6
    assert stats.companies_by_sector_split == {
        ("Banks", "train"): 2,
        ("Banks", "test"): 1,
        ("Tech", "train"): 2,
        ("Tech", "test"): 1,
    }
    assert stats.errors == []

    lines = format_stats(stats)
    assert lines[0].startswith("dataset: 19 packets")
    assert "  full            8      4     12" in lines
    assert lines[-1] == "manifest check: OK"


def test_stats_report_manifest_problems(built: list[dict], dataset_settings: Settings) -> None:
    (dataset_settings.paths.packets_dir / built[0]["file"]).write_bytes(b"corrupt")

    stats = compute_stats(dataset_settings)

    assert any("sha256" in e for e in stats.errors)
    assert format_stats(stats)[-len(stats.errors) - 1].startswith("manifest check: ")


def test_missing_manifest_raises(dataset_settings: Settings) -> None:
    with pytest.raises(DatasetError, match="--step packets"):
        compute_stats(dataset_settings)
