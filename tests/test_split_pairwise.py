"""Tests for quorum.split.pairwise: pair features, the feature matrix and model loading."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from quorum.pdfutils.pages import PageFeatures
from quorum.split.pairwise import (
    FEATURE_NAMES,
    PairwiseSplitter,
    SplitterModelError,
    adjacent_cosines,
    make_bundle,
    pair_features,
    pair_matrix,
)


def page(index: int, *lines: str, footer: int | None = None, chars: int = 100) -> PageFeatures:
    return PageFeatures(
        index=index,
        text="\n".join(lines),
        top_lines=list(lines),
        char_count=chars,
        footer_page_number=footer,
        largest_font_size=12.0,
    )


def test_pair_features_keys_and_values() -> None:
    prev = page(0, "Acme Corp annual report 2024", "body", footer=4, chars=99)
    cur = page(1, "EXHIBIT 21", "SUBSIDIARIES", footer=5, chars=49)

    features = pair_features(prev, cur, tfidf_cosine=0.25)

    assert list(features) == list(FEATURE_NAMES)
    assert features["signal_exhibit_header"] == 1.0
    assert features["signal_cover_page"] == 0.0
    assert features["tfidf_cosine"] == 0.25
    assert features["footer_continuity"] == 1.0
    assert features["char_ratio"] == pytest.approx(0.5)
    assert features["largest_font_size"] == 12.0
    assert features["top_upper_share"] == 1.0
    assert features["first_line_changed"] == 1.0


def test_first_line_change_ignores_digits_and_case() -> None:
    prev = page(0, "ACME CORP Page 3", footer=3)
    cur = page(1, "Acme Corp page 4", footer=None)
    features = pair_features(prev, cur, 0.0)
    assert features["first_line_changed"] == 0.0
    assert features["footer_continuity"] == 0.0
    assert pair_features(page(0), page(1), 0.0)["first_line_changed"] == 0.0  # both blank


def test_pair_matrix_and_cosines() -> None:
    pages = [page(0, "alpha beta gamma"), page(1, "alpha beta gamma"), page(2, "delta epsilon"), page(3)]
    vectorizer = TfidfVectorizer().fit([p.text for p in pages])

    cosines = adjacent_cosines(pages, vectorizer)
    matrix = pair_matrix(pages, vectorizer)

    assert cosines == pytest.approx([1.0, 0.0, 0.0])
    assert matrix.shape == (3, len(FEATURE_NAMES))
    assert pair_matrix(pages[:1], vectorizer).shape == (0, len(FEATURE_NAMES))


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PairwiseSplitter.load(tmp_path / "missing.joblib")

    garbage = tmp_path / "garbage.joblib"
    garbage.write_bytes(b"not a joblib file")
    with pytest.raises(SplitterModelError, match="cannot read"):
        PairwiseSplitter.load(garbage)

    bundle = make_bundle(object(), object(), 0.4, "2026-01-01T00:00:00+00:00")
    old = tmp_path / "old.joblib"
    joblib.dump({**bundle, "version": 0}, old)
    with pytest.raises(SplitterModelError, match="version"):
        PairwiseSplitter.load(old)

    other = tmp_path / "other.joblib"
    joblib.dump({**bundle, "feature_names": ["x"]}, other)
    with pytest.raises(SplitterModelError, match="feature names"):
        PairwiseSplitter.load(other)


def test_single_page_packet_is_one_document() -> None:
    splitter = PairwiseSplitter(vectorizer=None, model=None, threshold=0.5)
    assert splitter.predict_starts([page(0, "only page")]) == [0]
    assert splitter.predict_starts([]) == []
