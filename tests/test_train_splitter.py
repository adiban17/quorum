"""Tests for quorum.eval.train_splitter and the page-feature cache (synthetic manifests, tmp_path)."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from quorum.config import Settings, SplitSettings
from quorum.eval import split_data
from quorum.eval.split_data import cache_path, cached_features, load_split_packets
from quorum.eval.train_splitter import (
    format_train_result,
    holdout_companies,
    partition,
    train_splitter,
    tune_threshold,
)
from quorum.pdfutils.pages import extract_page_features
from quorum.simulator.files import DatasetError
from quorum.split.pairwise import PairwiseSplitter, model_path
from split_support import annual_filing, full_packet, write_manifest

TRAIN_TICKERS = ("AAA", "BBB", "CCC", "DDD")


@pytest.fixture
def train_settings(sec_settings: Settings) -> Settings:
    return sec_settings.model_copy(update={"split": SplitSettings(validation_fraction=0.25)})


def _bundle(packet_id: str, split: str, tickers: tuple[str, ...]) -> tuple:
    docs = [(t, annual_filing(t)[i % 4]) for i, t in enumerate(tickers)]
    return (packet_id, "bundle", split, docs)


def _dataset(settings: Settings) -> list[dict]:
    packets = [full_packet(f"pkt_{i + 1:04d}", "train", t) for i, t in enumerate(TRAIN_TICKERS)]
    packets.append(_bundle("pkt_0005", "train", ("AAA", "CCC")))
    packets.append(full_packet("pkt_0006", "test", "TTT"))
    return write_manifest(settings, packets)


def test_load_split_packets(train_settings: Settings) -> None:
    _dataset(train_settings)
    train = load_split_packets(train_settings, "train")
    test = load_split_packets(train_settings, "test")

    assert [p.packet_id for p in train] == ["pkt_0001", "pkt_0002", "pkt_0003", "pkt_0004", "pkt_0005"]
    assert [p.packet_id for p in test] == ["pkt_0006"]
    assert train[4].companies == ("AAA", "CCC")
    assert test[0].true_starts == [0, 6, 7, 9]
    assert test[0].true_ranges == ((0, 5), (6, 6), (7, 8), (9, 10))


def test_holdout_is_grouped_and_seeded(train_settings: Settings) -> None:
    _dataset(train_settings)
    packets = load_split_packets(train_settings, "train")

    held = holdout_companies(packets, 0.25, seed=42)
    assert len(held) == 1
    assert held == holdout_companies(packets, 0.25, seed=42)
    fit, validation = partition(packets, held)
    assert not {c for p in fit for c in p.companies} & held  # no held-out page is ever fitted
    assert all(held & set(p.companies) for p in validation)
    assert len(fit) + len(validation) == len(packets)

    bundle = next(p for p in packets if p.packet_id == "pkt_0005")
    assert (bundle in validation) == bool(held & {"AAA", "CCC"})


def test_holdout_needs_two_companies(train_settings: Settings) -> None:
    write_manifest(train_settings, [full_packet("pkt_0001", "train", "AAA")])
    with pytest.raises(DatasetError, match="at least 2 train companies"):
        holdout_companies(load_split_packets(train_settings, "train"), 0.2, 42)


def test_train_splitter_saves_a_model_that_predicts_starts(train_settings: Settings) -> None:
    _dataset(train_settings)
    progress: list[tuple[int, int]] = []

    result = train_splitter(train_settings, progress=lambda done, total: progress.append((done, total)))

    path = model_path(train_settings)
    assert path.is_file() and result.model_path == str(path)
    assert progress == [(5, 5)]
    assert result.validation.packets >= 1 and result.train.packets >= 1
    assert result.final_packets == 5
    assert 0.05 <= result.threshold <= 0.95
    assert result.train.f1 == pytest.approx(1.0)
    assert any("threshold" in line for line in format_train_result(result))

    bundle = joblib.load(path)
    assert bundle["threshold"] == result.threshold
    splitter = PairwiseSplitter.load(path)
    assert splitter.threshold == result.threshold
    (test_packet,) = load_split_packets(train_settings, "test")
    pages = extract_page_features(test_packet.path)
    assert splitter.predict_starts(pages) == test_packet.true_starts


def test_saved_threshold_is_used(train_settings: Settings) -> None:
    _dataset(train_settings)
    train_splitter(train_settings)
    (test_packet,) = load_split_packets(train_settings, "test")
    pages = extract_page_features(test_packet.path)

    bundle = joblib.load(model_path(train_settings))
    bundle["threshold"] = 1.01  # no probability reaches it: one document
    assert PairwiseSplitter.from_bundle(bundle).predict_starts(pages) == [0]
    bundle["threshold"] = 0.0  # every page starts a document
    assert PairwiseSplitter.from_bundle(bundle).predict_starts(pages) == list(range(len(pages)))


def test_tune_threshold_prefers_best_f1_then_closest_to_half(train_settings: Settings) -> None:
    import numpy as np

    _dataset(train_settings)
    (packet,) = load_split_packets(train_settings, "test")  # boundaries at pages 6, 7, 9
    scores = np.full(packet.page_count - 1, 0.1)
    for page in (6, 7, 9):
        scores[page - 1] = 0.9
    # Every threshold in (0.1, 0.9] is perfect; 0.5 is the closest to 0.5.
    assert tune_threshold([packet], [scores]) == 0.5
    scores[5] = 0.3  # page 6 only reaches 0.3: thresholds 0.11..0.30 stay perfect
    assert tune_threshold([packet], [scores]) == 0.3


def test_train_splitter_without_train_packets(train_settings: Settings) -> None:
    write_manifest(train_settings, [full_packet("pkt_0001", "test", "TTT")])
    with pytest.raises(DatasetError, match="no train packets"):
        train_splitter(train_settings)


def test_feature_cache_is_reused_and_versioned(
    train_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dataset(train_settings)
    (packet,) = load_split_packets(train_settings, "test")
    first = cached_features(train_settings, packet)
    assert cache_path(train_settings, packet.sha256).is_file()

    def boom(_path: Path) -> list:
        raise AssertionError("cache was not used")

    monkeypatch.setattr(split_data, "extract_page_features", boom)
    assert cached_features(train_settings, packet) == first

    joblib.dump({"version": -1, "pages": []}, cache_path(train_settings, packet.sha256))
    with pytest.raises(AssertionError, match="cache was not used"):
        cached_features(train_settings, packet)  # stale version: recomputed
