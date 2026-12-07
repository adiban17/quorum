"""Pairwise page-boundary splitter: a classifier scores every (previous page, page) pair.

The model file (models/splitter.joblib) is written by quorum.eval.train_splitter and holds the tf-idf
vectoriser, the GradientBoostingClassifier, the tuned threshold and the feature names.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from quorum.config import Settings
from quorum.pdfutils.pages import PageFeatures
from quorum.split.base import normalise_starts
from quorum.split.rules import SIGNAL_NAMES, page_signals

MODEL_FILENAME = "splitter.joblib"
MODEL_VERSION = 1

EXTRA_FEATURES = (
    "tfidf_cosine",
    "footer_continuity",
    "char_ratio",
    "digit_ratio_diff",
    "largest_font_size",
    "top_upper_share",
    "first_line_changed",
)
FEATURE_NAMES: tuple[str, ...] = tuple(f"signal_{name}" for name in SIGNAL_NAMES) + EXTRA_FEATURES

_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


class SplitterModelError(RuntimeError):
    """The model file cannot be used (unreadable, other version, other feature names)."""


def model_path(settings: Settings) -> Path:
    return settings.paths.models_dir / MODEL_FILENAME


def _first_line_key(page: PageFeatures) -> str:
    if not page.top_lines:
        return ""
    return _SPACES.sub(" ", _DIGITS.sub("", page.top_lines[0].lower())).strip()


def _upper_share(lines: Sequence[str]) -> float:
    letters = [ch for line in lines for ch in line if ch.isalpha()]
    return sum(ch.isupper() for ch in letters) / len(letters) if letters else 0.0


def pair_features(prev: PageFeatures, cur: PageFeatures, tfidf_cosine: float) -> dict[str, float]:
    """Features of the boundary between prev and cur, keyed and ordered as FEATURE_NAMES."""
    signals = page_signals(cur, prev)
    features: dict[str, float] = {f"signal_{name}": float(signals[name]) for name in SIGNAL_NAMES}
    continuity = (
        prev.footer_page_number is not None
        and cur.footer_page_number is not None
        and cur.footer_page_number == prev.footer_page_number + 1
    )
    prev_key, cur_key = _first_line_key(prev), _first_line_key(cur)
    features.update(
        {
            "tfidf_cosine": float(tfidf_cosine),
            "footer_continuity": float(continuity),
            "char_ratio": (cur.char_count + 1) / (prev.char_count + 1),
            "digit_ratio_diff": cur.digit_ratio - prev.digit_ratio,
            "largest_font_size": cur.largest_font_size,
            "top_upper_share": _upper_share(cur.top_lines),
            "first_line_changed": float(bool(prev_key or cur_key) and prev_key != cur_key),
        }
    )
    return features


def adjacent_cosines(pages: Sequence[PageFeatures], vectorizer: Any) -> np.ndarray:
    """Cosine similarity of each page with the one before it (length len(pages) - 1).

    TfidfVectorizer rows are L2-normalised, so the cosine is the row dot product (0 for an empty page).
    """
    if len(pages) < 2:
        return np.zeros(0)
    matrix = vectorizer.transform([p.text for p in pages])
    return np.asarray(matrix[1:].multiply(matrix[:-1]).sum(axis=1)).ravel()


def pair_matrix(pages: Sequence[PageFeatures], vectorizer: Any) -> np.ndarray:
    """One row of FEATURE_NAMES values per page 1..n-1 (the pair it forms with the page before)."""
    if len(pages) < 2:
        return np.zeros((0, len(FEATURE_NAMES)))
    cosines = adjacent_cosines(pages, vectorizer)
    rows = []
    for i in range(1, len(pages)):
        features = pair_features(pages[i - 1], pages[i], float(cosines[i - 1]))
        rows.append([features[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=float)


def make_bundle(vectorizer: Any, model: Any, threshold: float, trained_at: str) -> dict[str, Any]:
    return {
        "version": MODEL_VERSION,
        "vectorizer": vectorizer,
        "model": model,
        "threshold": float(threshold),
        "feature_names": list(FEATURE_NAMES),
        "trained_at": trained_at,
    }


class PairwiseSplitter:
    method = "pairwise"

    def __init__(self, vectorizer: Any, model: Any, threshold: float) -> None:
        self.vectorizer = vectorizer
        self.model = model
        self.threshold = threshold

    @classmethod
    def from_bundle(cls, bundle: Any) -> PairwiseSplitter:
        if not isinstance(bundle, dict) or bundle.get("version") != MODEL_VERSION:
            raise SplitterModelError(f"model version is not {MODEL_VERSION}; retrain with train-splitter")
        if list(bundle.get("feature_names", [])) != list(FEATURE_NAMES):
            raise SplitterModelError("model feature names differ from this code; retrain with train-splitter")
        return cls(bundle["vectorizer"], bundle["model"], float(bundle["threshold"]))

    @classmethod
    def load(cls, path: Path) -> PairwiseSplitter:
        """Load a bundle written by train_splitter. Raises FileNotFoundError or SplitterModelError."""
        if not path.is_file():
            raise FileNotFoundError(f"splitter model not found: {path}")
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # any unpickling problem means the file is unusable
            raise SplitterModelError(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
        return cls.from_bundle(bundle)

    def boundary_scores(self, pages: Sequence[PageFeatures]) -> np.ndarray:
        """Probability that page i starts a document, for pages 1..n-1."""
        if len(pages) < 2:
            return np.zeros(0)
        return self.model.predict_proba(pair_matrix(pages, self.vectorizer))[:, 1]

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        scores = self.boundary_scores(pages)
        starts = [i + 1 for i, score in enumerate(scores) if score >= self.threshold]
        return normalise_starts(starts, len(pages))
