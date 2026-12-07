"""Tests for quorum.eval.train_splitter (company folds, OOF scoring, ablation, hybrid tuning) and the feature
cache. Tiny synthetic manifests under tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from quorum.config import Settings, SplitSettings
from quorum.eval import split_data
from quorum.eval import train_splitter as ts
from quorum.eval.split_data import (
    FEATURES_VERSION,
    EvalPacket,
    cache_path,
    cached_features,
    file_sha256,
    load_split_packets,
)
from quorum.eval.train_splitter import (
    FoldPlan,
    TrainData,
    balanced_weights,
    company_folds,
    format_train_result,
    oof_path,
    oof_probabilities,
    recommend,
    run_ablation,
    train_splitter,
    tune_hybrid,
    tune_threshold,
)
from quorum.pdfutils.pages import extract_page_features
from quorum.simulator.files import DatasetError
from quorum.split.hybrid import HybridSplitter
from quorum.split.pairwise import BASELINE, MODEL_VERSION, PairwiseSplitter, Variant, model_path
from split_support import annual_filing, body, full_packet, write_manifest, write_pdf

SECTORS = {"AAA": "Banks", "BBB": "Banks", "CCC": "Banks", "DDD": "Tech", "EEE": "Tech", "FFF": "Tech"}


@pytest.fixture
def train_settings(sec_settings: Settings) -> Settings:
    return sec_settings.model_copy(update={"split": SplitSettings(cv_folds=3)})


def _bundle(packet_id: str, split: str, tickers: tuple[str, ...]) -> tuple:
    docs = [(t, annual_filing(t)[i % 4]) for i, t in enumerate(tickers)]
    return (packet_id, "bundle", split, docs)


def _dataset(settings: Settings) -> list[dict]:
    packets = [full_packet(f"pkt_{i + 1:04d}", "train", t) for i, t in enumerate(SECTORS)]
    packets.append(_bundle("pkt_0007", "train", ("AAA", "DDD")))
    packets.append(full_packet("pkt_0008", "test", "TTT"))
    return write_manifest(settings, packets, {**SECTORS, "TTT": "Tech"})


def _packet(packet_id: str, *companies: str) -> EvalPacket:
    return EvalPacket(packet_id, "full", "train", Path("x.pdf"), "0" * 64, 2, companies, ((0, 1),))


# --------------------------------------------------------------------------- folds


def test_company_folds_are_sector_stratified_and_seeded() -> None:
    folds = company_folds(SECTORS, SECTORS, k=3, seed=42)

    assert folds == company_folds(reversed(list(SECTORS)), SECTORS, k=3, seed=42)
    assert sorted(folds.values()) == [0, 0, 1, 1, 2, 2]
    for fold in range(3):  # each fold gets one bank and one tech company
        members = [t for t, f in folds.items() if f == fold]
        assert sorted(SECTORS[t] for t in members) == ["Banks", "Tech"]
    assert set(company_folds(["X", "Y"], {}, k=5, seed=1).values()) == {0, 1}  # k capped, Unknown sector
    with pytest.raises(DatasetError, match="at least 2 train companies"):
        company_folds(["X"], {}, k=5, seed=1)


def test_fold_plan_bundle_rule() -> None:
    plan = FoldPlan({"A": 0, "B": 1, "C": 0})
    single_a, single_b = _packet("p1", "A"), _packet("p2", "B")
    same_fold, cross_fold = _packet("p3", "A", "C"), _packet("p4", "A", "B")
    packets = [single_a, single_b, same_fold, cross_fold]

    assert plan.k == 2
    assert plan.fit_packets(packets, 0) == [single_b]  # nothing with A or C trains fold 0
    assert plan.fit_packets(packets, 1) == [single_a, same_fold]  # p4 has B, held out in fold 1
    assert plan.scored_packets(packets, 0) == [single_a, same_fold]
    assert plan.scored_packets(packets, 1) == [single_b]
    assert plan.excluded(packets) == [cross_fold]  # never scored by any fold


def test_oof_scores_only_packets_whose_companies_share_a_fold(train_settings: Settings) -> None:
    _dataset(train_settings)
    packets = load_split_packets(train_settings, "train")
    data = TrainData.build(packets, split_data.features_for(train_settings, packets))
    folds = {t: (0 if t in ("AAA", "BBB", "EEE") else 1) for t in SECTORS}  # AAA and DDD apart

    probs = oof_probabilities(data, FoldPlan(folds), BASELINE, seed=42)

    assert set(probs) == {"pkt_0001", "pkt_0002", "pkt_0003", "pkt_0004", "pkt_0005", "pkt_0006"}
    assert all(len(probs[p.packet_id]) == p.page_count - 1 for p in packets if p.packet_id in probs)


# --------------------------------------------------------------------------- tuning


def test_tune_threshold_prefers_best_f1_then_closest_to_half() -> None:
    truth = np.array([False, True, False, True, True])
    probs = np.array([0.1, 0.9, 0.1, 0.9, 0.9])
    assert tune_threshold(truth, probs) == 0.5  # 0.11..0.90 are all perfect
    probs[1] = 0.3  # thresholds 0.11..0.30 stay perfect
    assert tune_threshold(truth, probs) == 0.3


def test_tune_hybrid_grid_and_tie_break() -> None:
    truth = np.array([True, False, True, False])
    rules = np.array([True, True, False, False])
    probs = np.array([0.30, 0.10, 0.95, 0.20])
    # Perfect for veto 0.11..0.30 (keeps page 1, vetoes page 2) and strong 0.80..0.95 (adds page 3).
    # Ties go to the setting closest to the rules alone: the highest strong, then the lowest veto.
    assert tune_hybrid(truth, probs, rules) == (0.11, 0.95)


def test_tune_hybrid_can_reduce_to_rules() -> None:
    truth = np.array([True, False, True])
    rules = np.array([True, False, True])
    probs = np.array([0.2, 0.6, 0.1])
    assert tune_hybrid(truth, probs, rules) == (0.0, 0.99)  # veto nothing, add nothing


def test_balanced_weights_reach_the_classifier(
    train_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = balanced_weights(np.array([0, 0, 0, 1]))
    assert weights == pytest.approx([2 / 3, 2 / 3, 2 / 3, 2.0])
    assert weights[:3].sum() == pytest.approx(weights[3:].sum())

    _dataset(train_settings)
    packets = load_split_packets(train_settings, "train")
    data = TrainData.build(packets, split_data.features_for(train_settings, packets))
    seen: list[object] = []
    original = ts.GradientBoostingClassifier.fit

    def spy(
        self: ts.GradientBoostingClassifier, x: np.ndarray, y: np.ndarray, sample_weight: object = None
    ) -> ts.GradientBoostingClassifier:
        seen.append(sample_weight)
        return original(self, x, y, sample_weight=sample_weight)

    monkeypatch.setattr(ts.GradientBoostingClassifier, "fit", spy)
    ts.fit_variant(data, packets, Variant("c", balanced=True), seed=1)
    ts.fit_variant(data, packets, BASELINE, seed=1)
    assert seen[0] is not None and seen[1] is None


# --------------------------------------------------------------------------- ablation


def test_run_ablation_greedy_combination(monkeypatch: pytest.MonkeyPatch) -> None:
    f1 = {
        "baseline": 0.80,
        "a_no_company": 0.85,
        "b_context": 0.90,
        "c_balanced": 0.70,
        "d_no_style": 0.82,
        "b_context+a_no_company": 0.92,
        "b_context+a_no_company+d_no_style": 0.91,
    }
    scored: list[str] = []

    def fake_score(
        data: object, plan: object, variant: Variant, seed: int
    ) -> tuple[ts.VariantScore, dict[str, np.ndarray]]:
        scored.append(variant.name)
        return ts.VariantScore(variant, 0.5, 0.0, 0.0, f1[variant.name], 0.0), {variant.name: np.zeros(0)}

    monkeypatch.setattr(ts, "score_variant", fake_score)
    scores, best, probs = run_ablation(None, None, 1, lambda _m: None)  # type: ignore[arg-type]

    assert scored == [
        *(v.name for v in ts.VARIANTS),
        "b_context+a_no_company",
        "b_context+a_no_company+d_no_style",
    ]
    assert best.variant.name == "b_context+a_no_company"
    assert best.variant.drop == ("tfidf_cosine", "first_line_changed") and best.variant.context
    assert not best.variant.balanced
    assert list(probs) == ["b_context+a_no_company"]
    assert len(scores) == 7


def test_recommend_prefers_simpler_on_ties() -> None:
    def methods(rules: float, pairwise: float, hybrid: float) -> dict:
        return {
            m: {"overall": {"f1": f}} for m, f in zip(ts.METHOD_ORDER, (rules, pairwise, hybrid), strict=True)
        }

    assert recommend(methods(0.9, 0.9, 0.9)) == "rules"
    assert recommend(methods(0.8, 0.9, 0.9)) == "pairwise"
    assert recommend(methods(0.8, 0.85, 0.9)) == "hybrid"


# --------------------------------------------------------------------------- end to end


def test_train_splitter_end_to_end(train_settings: Settings) -> None:
    _dataset(train_settings)
    progress: list[tuple[int, int]] = []
    messages: list[str] = []

    result = train_splitter(
        train_settings, progress=lambda d, t: progress.append((d, t)), log=messages.append
    )

    assert progress == [(7, 7)]
    assert result.folds == 3 and result.final_packets == 7
    assert result.oof_packets + result.excluded_bundles == 7
    assert any("bundles span folds" in m for m in messages)
    names = [row["variant"] for row in result.variants]
    assert names[:5] == [v.name for v in ts.VARIANTS]
    assert sum(row["chosen"] for row in result.variants) == 1
    assert result.chosen_variant in names
    assert set(result.methods) == {"rules", "pairwise", "hybrid"}
    assert result.methods["rules"]["overall"]["f1"] == 1.0
    assert result.recommended_method == "rules"  # everything is perfect here; ties go to rules
    assert 0.0 <= result.veto_threshold <= 0.5 and 0.8 <= result.strong_threshold <= 0.99
    assert any("recommended split.method" in line for line in format_train_result(result))

    report = json.loads((train_settings.project_root / "reports" / "split_ablation.json").read_text())
    assert report["chosen_variant"] == result.chosen_variant
    assert [row["variant"] for row in report["variants"]] == names
    assert report["hybrid"] == {
        "veto_threshold": result.veto_threshold,
        "strong_threshold": result.strong_threshold,
    }

    bundle = joblib.load(model_path(train_settings))
    assert bundle["version"] == MODEL_VERSION == 5
    assert bundle["variant"]["name"] == result.chosen_variant
    assert bundle["threshold"] == result.threshold
    assert bundle["validation"]["recommended_method"] == "rules"

    sidecar = joblib.load(oof_path(train_settings))
    assert result.oof_path == str(oof_path(train_settings))
    assert sidecar["trained_at"] == bundle["trained_at"] and sidecar["version"] == 5
    assert sidecar["variant"] == bundle["variant"]
    assert (sidecar["threshold"], sidecar["veto_threshold"], sidecar["strong_threshold"]) == (
        bundle["threshold"],
        bundle["veto_threshold"],
        bundle["strong_threshold"],
    )
    train_ids = {p.packet_id for p in load_split_packets(train_settings, "train")}
    assert len(sidecar["probs"]) == result.oof_packets and set(sidecar["probs"]) <= train_ids
    for packet in load_split_packets(train_settings, "train"):
        if packet.packet_id in sidecar["probs"]:
            assert len(sidecar["probs"][packet.packet_id]) == packet.page_count - 1

    (test_packet,) = load_split_packets(train_settings, "test")
    pages = extract_page_features(test_packet.path)
    assert PairwiseSplitter.load(model_path(train_settings)).predict_starts(pages) == test_packet.true_starts
    assert HybridSplitter.load(model_path(train_settings)).predict_starts(pages) == test_packet.true_starts


def test_load_split_packets(train_settings: Settings) -> None:
    _dataset(train_settings)
    train = load_split_packets(train_settings, "train")
    (test,) = load_split_packets(train_settings, "test")

    assert [p.packet_id for p in train] == [f"pkt_{i:04d}" for i in range(1, 8)]
    assert len(load_split_packets(train_settings, None)) == 8
    assert train[6].companies == ("AAA", "DDD")
    assert test.true_starts == [0, 6, 7, 9]
    assert test.true_ranges == ((0, 5), (6, 6), (7, 8), (9, 10))


def test_train_splitter_errors(train_settings: Settings) -> None:
    write_manifest(train_settings, [full_packet("pkt_0001", "test", "TTT")])
    with pytest.raises(DatasetError, match="no train packets"):
        train_splitter(train_settings)
    write_manifest(train_settings, [full_packet("pkt_0001", "train", "AAA")])
    with pytest.raises(DatasetError, match="at least 2 train companies"):
        train_splitter(train_settings)


def test_feature_cache_is_reused_and_versioned(
    train_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dataset(train_settings)
    (packet,) = load_split_packets(train_settings, "test")
    first = cached_features(train_settings, packet)
    key = cache_path(train_settings, packet.packet_id, file_sha256(packet.path))
    assert key.is_file()
    assert (
        key.name == f"pkt_0008_{file_sha256(packet.path)}_v{FEATURES_VERSION}.joblib"
        and FEATURES_VERSION == 5
    )

    def boom(_path: Path) -> list:
        raise AssertionError("cache was not used")

    monkeypatch.setattr(split_data, "extract_page_features", boom)
    assert cached_features(train_settings, packet) == first

    joblib.dump({"version": 2, "pages": []}, key)
    with pytest.raises(AssertionError, match="cache was not used"):
        cached_features(train_settings, packet)  # an old version inside the file: recomputed


def test_changed_pdf_bytes_miss_the_cache(train_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    _dataset(train_settings)
    (packet,) = load_split_packets(train_settings, "test")
    cached_features(train_settings, packet)
    calls: list[Path] = []
    real = split_data.extract_page_features

    def counting(path: Path) -> list:
        calls.append(path)
        return real(path)

    monkeypatch.setattr(split_data, "extract_page_features", counting)
    cached_features(train_settings, packet)
    assert calls == []  # same bytes: a hit

    write_pdf(packet.path, [body("TTT", 3)])  # re-rendered packet, same packet_id and manifest sha256
    pages = cached_features(train_settings, packet)

    assert calls == [packet.path] and len(pages) == 1
    assert len(list(train_settings.paths.features_dir.glob("pkt_0008_*.joblib"))) == 2
