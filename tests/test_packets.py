"""Tests for quorum.simulator.packets, with tiny generated PDFs."""

from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter

import pymupdf
import pytest

from conftest import DEFAULT_SECTORS, write_rendered_dataset
from quorum.config import Settings
from quorum.simulator.files import DatasetError
from quorum.simulator.packets import (
    KIND_BUNDLE,
    KIND_FULL,
    KIND_SINGLE,
    MANIFEST_FIELDS,
    PACKET_FIELDS,
    SPLIT_TEST,
    SPLIT_TRAIN,
    attachment_name,
    build_packets,
    is_bundle_candidate,
    is_single_candidate,
    manifest_path,
    packets_index_path,
    split_companies,
    splits_path,
    validate_manifest,
)
from quorum.simulator.render import rendered_path

ALL_TICKERS = [t for tickers in DEFAULT_SECTORS.values() for t in tickers]
NAME_PATTERNS = [
    r"docs_\d{4}_\d{2}_\d{2}\.pdf",
    r"scan\d{4}\.pdf",
    r"Q[1-4] pack\.pdf",
    r"filings_batch_\d{1,3}\.pdf",
]


def _manifest(settings: Settings) -> list[dict]:
    return [json.loads(line) for line in manifest_path(settings).read_text().splitlines()]


@pytest.fixture
def built(dataset_settings: Settings) -> list[dict]:
    write_rendered_dataset(dataset_settings)
    result = build_packets(dataset_settings)
    assert result.errors == []
    return _manifest(dataset_settings)


def _split_of(settings: Settings) -> dict[str, str]:
    return {
        json.loads(line)["ticker"]: json.loads(line)["split"]
        for line in splits_path(settings).read_text().splitlines()
    }


# --------------------------------------------------------------------------- split


def test_split_is_deterministic_with_per_sector_counts(dataset_settings: Settings) -> None:
    rows = write_rendered_dataset(dataset_settings)

    first = split_companies(rows, dataset_settings)
    second = split_companies(list(reversed(rows)), dataset_settings)

    assert first == second
    assert list(first) == sorted(ALL_TICKERS)
    per_sector = Counter((s.sector, s.split) for s in first.values())
    assert per_sector == {
        ("Banks", SPLIT_TEST): 1,
        ("Banks", SPLIT_TRAIN): 2,
        ("Tech", SPLIT_TEST): 1,
        ("Tech", SPLIT_TRAIN): 2,
    }


def test_split_unknown_sector_and_small_sector(
    dataset_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    rows = [
        {"ticker": "AAA", "cik": "0000000001", "sector": None},
        {"ticker": "BBB", "cik": "0000000002", "sector": "Solo"},
    ]

    splits = split_companies(rows, dataset_settings)

    assert splits["AAA"].sector == "Unknown"
    assert {s.split for s in splits.values()} == {SPLIT_TEST}
    assert "none left for train" in caplog.text


# --------------------------------------------------------------------------- packets


def test_full_packets_order_and_ranges(built: list[dict], dataset_settings: Settings) -> None:
    full = [e for e in built if e["kind"] == KIND_FULL]

    assert len(full) == 12  # one 10-K and one 10-Q per company
    assert [e["packet_id"] for e in built] == [f"pkt_{n:04d}" for n in range(1, len(built) + 1)]
    ten_k = next(e for e in full if e["docs"][0]["ticker"] == "BKA" and e["docs"][0]["form"] == "10-K")
    assert [(d["raw_type"], d["start_page"], d["end_page"]) for d in ten_k["docs"]] == [
        ("10-K", 1, 2),
        ("EX-21", 3, 3),
        ("EX-31.1", 4, 4),
    ]
    assert ten_k["page_count"] == 4
    assert ten_k["split"] == _split_of(dataset_settings)["BKA"]
    with pymupdf.open(dataset_settings.paths.packets_dir / ten_k["file"]) as doc:
        assert "BKA EX-21" in doc[2].get_text()


def test_full_packet_skipped_when_main_not_ok(
    dataset_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    rows = write_rendered_dataset(dataset_settings)
    for row in rows:
        if row["ticker"] == "BKA" and row["form"] == "10-K" and row["is_main"]:
            row.update(status="failed", pdf_path=None, page_count=None, error="boom")
    rendered_path(dataset_settings).write_text("".join(json.dumps(r) + "\n" for r in rows))

    build_packets(dataset_settings)

    full = [e for e in _manifest(dataset_settings) if e["kind"] == KIND_FULL]
    assert len(full) == 11
    assert not any(e["docs"][0]["ticker"] == "BKA" and e["docs"][0]["form"] == "10-K" for e in full)
    assert "main document not rendered ok" in caplog.text


def test_bundle_and_single_rules(built: list[dict], dataset_settings: Settings) -> None:
    split_of = _split_of(dataset_settings)
    bundles = [e for e in built if e["kind"] == KIND_BUNDLE]
    singles = [e for e in built if e["kind"] == KIND_SINGLE]
    assert len(bundles) == 4 and len(singles) == 3

    for packet in bundles:
        tickers = [d["ticker"] for d in packet["docs"]]
        assert 2 <= len(tickers) <= 3
        assert len(set(tickers)) == len(tickers)
        assert {split_of[t] for t in tickers} == {packet["split"]}
        assert all(is_bundle_candidate({**d, "is_main": d["doc_type"] == d["form"]}) for d in packet["docs"])
    for packet in singles:
        (doc,) = packet["docs"]
        assert split_of[doc["ticker"]] == packet["split"]
        assert is_single_candidate({**doc, "is_main": doc["doc_type"] == doc["form"]})

    used = [(d["accession"], d["raw_type"]) for p in bundles + singles for d in p["docs"]]
    assert len(used) == len(set(used))  # no document reused across bundle/single packets


def test_build_is_deterministic(dataset_settings: Settings) -> None:
    write_rendered_dataset(dataset_settings)
    build_packets(dataset_settings)
    first = manifest_path(dataset_settings).read_text()

    build_packets(dataset_settings)

    assert manifest_path(dataset_settings).read_text() == first


def test_packet_index_has_no_ground_truth(built: list[dict], dataset_settings: Settings) -> None:
    index = [json.loads(line) for line in packets_index_path(dataset_settings).read_text().splitlines()]

    assert list(built[0]) == list(MANIFEST_FIELDS)
    assert [list(p) for p in index] == [list(PACKET_FIELDS)] * len(built)
    assert index == [{k: e[k] for k in PACKET_FIELDS} for e in built]


def test_oversize_packets_are_dropped(dataset_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    write_rendered_dataset(dataset_settings)
    settings = dataset_settings.model_copy(
        update={"dataset": dataset_settings.dataset.model_copy(update={"max_packet_mb": 0.000001})}
    )

    result = build_packets(settings)

    assert (result.full, result.bundle, result.single, result.dropped) == (0, 0, 0, 19)
    assert _manifest(settings) == []
    assert list((settings.paths.packets_dir / "pdf").glob("*.pdf")) == []
    assert "Dropping full packet" in caplog.text


def test_rebuild_removes_old_packet_files(dataset_settings: Settings) -> None:
    write_rendered_dataset(dataset_settings)
    stale = dataset_settings.paths.packets_dir / "pdf" / "pkt_9999.pdf"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")

    build_packets(dataset_settings)

    assert not stale.exists()


def test_missing_rendered_raises(dataset_settings: Settings) -> None:
    with pytest.raises(DatasetError, match="--step render"):
        build_packets(dataset_settings)


def test_attachment_names_are_neutral(built: list[dict]) -> None:
    rng = random.Random(7)
    names = [e["attachment_name"] for e in built] + [attachment_name(rng) for _ in range(500)]

    for name in names:
        assert any(re.fullmatch(p, name) for p in NAME_PATTERNS), name
        assert not any(t.lower() in name.lower() for t in ALL_TICKERS), name
        assert not re.search(r"10-?[KQ]|8-?K", name, re.IGNORECASE), name


# --------------------------------------------------------------------------- validate_manifest


def test_validate_manifest_accepts_built_dataset(built: list[dict], dataset_settings: Settings) -> None:
    assert validate_manifest(built, dataset_settings.paths.packets_dir) == []


def _full_with_three_docs(entries: list[dict]) -> int:
    return next(i for i, e in enumerate(entries) if len(e["docs"]) == 3 and e["kind"] == KIND_FULL)


def test_validate_manifest_catches_gap_and_overlap(built: list[dict], dataset_settings: Settings) -> None:
    i = _full_with_three_docs(built)
    gap = copy.deepcopy(built)
    gap[i]["docs"][1]["start_page"] += 1  # EX-21 starts at 4: page 3 belongs to nothing
    overlap = copy.deepcopy(built)
    overlap[i]["docs"][1]["start_page"] -= 1  # EX-21 starts at 2, inside the main doc

    assert any("gap" in e for e in validate_manifest(gap, dataset_settings.paths.packets_dir))
    assert any("overlapping" in e for e in validate_manifest(overlap, dataset_settings.paths.packets_dir))


def test_validate_manifest_catches_page_count_and_sha(built: list[dict], dataset_settings: Settings) -> None:
    i = _full_with_three_docs(built)
    pages = copy.deepcopy(built)
    pages[i]["page_count"] += 1
    errors = validate_manifest(pages, dataset_settings.paths.packets_dir)
    assert any("documents end at page 4 but page_count is 5" in e for e in errors)
    assert any("file has 4 pages but page_count is 5" in e for e in errors)

    path = dataset_settings.paths.packets_dir / built[i]["file"]
    path.write_bytes(path.read_bytes() + b"\n%tampered\n")
    errors = validate_manifest(built, dataset_settings.paths.packets_dir)
    assert errors == [f"{built[i]['packet_id']}: sha256 of {built[i]['file']} does not match"]


def test_validate_manifest_catches_split_leakage(built: list[dict], dataset_settings: Settings) -> None:
    leaked = copy.deepcopy(built)
    target = next(e for e in leaked if e["kind"] == KIND_SINGLE)
    target["split"] = SPLIT_TRAIN if target["split"] == SPLIT_TEST else SPLIT_TEST

    errors = validate_manifest(leaked, dataset_settings.paths.packets_dir)

    assert any(f"company {target['docs'][0]['ticker']} appears in more than one split" in e for e in errors)
