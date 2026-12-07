"""Pairwise page-boundary splitter: a classifier scores every (previous page, page) pair.

The model file (models/splitter.joblib) is written by quorum.eval.train_splitter. It holds the feature
variant, the tf-idf vectoriser (None when the variant does not use tfidf_cosine), the
GradientBoostingClassifier, the tuned pairwise threshold and the hybrid thresholds (see quorum.split.hybrid).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from quorum.config import Settings
from quorum.pdfutils.pages import PageFeatures, footer_step
from quorum.split.base import normalise_starts
from quorum.split.rules import PREV_PAGE_LABEL, SIGNAL_NAMES, is_start, page_signals, recent_labels

MODEL_FILENAME = "splitter.joblib"
# 2: variants, context, hybrid; 3: footer_continues / footer_breaks; 4: exhibit labels; 5: label edge cases
MODEL_VERSION = 5

EXTRA_FEATURES = (
    "tfidf_cosine",
    "footer_continues",
    "footer_breaks",
    "char_ratio",
    "digit_ratio_diff",
    "largest_font_size",
    "top_upper_share",
    "first_line_changed",
)
BASE_FEATURES: tuple[str, ...] = tuple(f"signal_{name}" for name in SIGNAL_NAMES) + EXTRA_FEATURES
CONTEXT_FEATURES = ("prev_rules_start", "next_rules_start")
ALL_FEATURES: tuple[str, ...] = BASE_FEATURES + CONTEXT_FEATURES
COMPANY_FEATURES = ("tfidf_cosine", "first_line_changed")  # ablation (a): company-specific wording
STYLE_FEATURES = ("top_upper_share", "largest_font_size")  # ablation (d): company typography

_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


class SplitterModelError(RuntimeError):
    """The model file cannot be used (unreadable, other version, unknown feature names)."""


def model_path(settings: Settings) -> Path:
    return settings.paths.models_dir / MODEL_FILENAME


@dataclass(frozen=True)
class Variant:
    """A pairwise feature set: BASE_FEATURES minus drop, plus CONTEXT_FEATURES if context; balanced means
    class-balanced sample weights when fitting."""

    name: str
    drop: tuple[str, ...] = ()
    context: bool = False
    balanced: bool = False

    @property
    def feature_names(self) -> tuple[str, ...]:
        names = tuple(n for n in BASE_FEATURES if n not in self.drop)
        return names + CONTEXT_FEATURES if self.context else names

    @property
    def uses_tfidf(self) -> bool:
        return "tfidf_cosine" in self.feature_names

    def combine(self, other: Variant) -> Variant:
        name = other.name if self.name == BASELINE.name else f"{self.name}+{other.name}"
        drop = tuple(n for n in BASE_FEATURES if n in self.drop or n in other.drop)
        return Variant(name, drop, self.context or other.context, self.balanced or other.balanced)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Variant:
        return cls(data["name"], tuple(data["drop"]), bool(data["context"]), bool(data["balanced"]))


BASELINE = Variant("baseline")


def _first_line_key(page: PageFeatures) -> str:
    if not page.top_lines:
        return ""
    return _SPACES.sub(" ", _DIGITS.sub("", page.top_lines[0].lower())).strip()


def _upper_share(lines: Sequence[str]) -> float:
    letters = [ch for line in lines for ch in line if ch.isalpha()]
    return sum(ch.isupper() for ch in letters) / len(letters) if letters else 0.0


def pair_features(
    prev: PageFeatures,
    cur: PageFeatures,
    tfidf_cosine: float,
    prev_label: str | None | object = PREV_PAGE_LABEL,
) -> dict[str, float]:
    """Features of the boundary between prev and cur, keyed and ordered as BASE_FEATURES. prev_label is the
    recent exhibit label (rules.recent_labels); by default prev's own label."""
    signals = page_signals(cur, prev, prev_label)
    features: dict[str, float] = {f"signal_{name}": float(signals[name]) for name in SIGNAL_NAMES}
    step = footer_step(prev, cur)  # None when either footer is unknown or the sections differ
    prev_key, cur_key = _first_line_key(prev), _first_line_key(cur)
    features.update(
        {
            "tfidf_cosine": float(tfidf_cosine),
            "footer_continues": float(step == "continues"),
            "footer_breaks": float(step == "breaks"),
            "char_ratio": (cur.char_count + 1) / (prev.char_count + 1),
            "digit_ratio_diff": cur.digit_ratio - prev.digit_ratio,
            "largest_font_size": cur.largest_font_size,
            "top_upper_share": _upper_share(cur.top_lines),
            "first_line_changed": float(bool(prev_key or cur_key) and prev_key != cur_key),
        }
    )
    return features


def rules_start_flags(pages: Sequence[PageFeatures]) -> list[bool]:
    """Whether the rules call each page a start; page 0 always starts a document."""
    labels = recent_labels(pages)
    return [i == 0 or is_start(page_signals(pages[i], pages[i - 1], labels[i])) for i in range(len(pages))]


def adjacent_cosines(pages: Sequence[PageFeatures], vectorizer: Any) -> np.ndarray:
    """Cosine similarity of each page with the one before it (length len(pages) - 1).

    TfidfVectorizer rows are L2-normalised, so the cosine is the row dot product (0 for an empty page).
    """
    if len(pages) < 2:
        return np.zeros(0)
    matrix = vectorizer.transform([p.text for p in pages])
    return np.asarray(matrix[1:].multiply(matrix[:-1]).sum(axis=1)).ravel()


def pair_table(pages: Sequence[PageFeatures], cosines: np.ndarray | None = None) -> np.ndarray:
    """One row of ALL_FEATURES values per page 1..n-1. cosines (length n-1) fills tfidf_cosine (else 0)."""
    if len(pages) < 2:
        return np.zeros((0, len(ALL_FEATURES)))
    flags = rules_start_flags(pages)
    labels = recent_labels(pages)
    rows = []
    for i in range(1, len(pages)):
        cosine = float(cosines[i - 1]) if cosines is not None else 0.0
        features = pair_features(pages[i - 1], pages[i], cosine, labels[i])
        features["prev_rules_start"] = float(flags[i - 1])
        features["next_rules_start"] = float(flags[i + 1]) if i + 1 < len(pages) else 0.0
        rows.append([features[name] for name in ALL_FEATURES])
    return np.asarray(rows, dtype=float)


def columns(feature_names: Sequence[str]) -> list[int]:
    """Indices of feature_names in ALL_FEATURES."""
    return [ALL_FEATURES.index(name) for name in feature_names]


def pair_matrix(pages: Sequence[PageFeatures], vectorizer: Any, feature_names: Sequence[str]) -> np.ndarray:
    """The feature_names columns of pair_table; tf-idf cosines are computed only when they are used."""
    cosines = None
    if "tfidf_cosine" in feature_names and vectorizer is not None:
        cosines = adjacent_cosines(pages, vectorizer)
    return pair_table(pages, cosines)[:, columns(feature_names)]


def make_bundle(
    variant: Variant,
    vectorizer: Any,
    model: Any,
    threshold: float,
    veto_threshold: float,
    strong_threshold: float,
    validation: dict[str, Any],
    trained_at: str,
) -> dict[str, Any]:
    return {
        "version": MODEL_VERSION,
        "variant": variant.to_dict(),
        "feature_names": list(variant.feature_names),
        "vectorizer": vectorizer,
        "model": model,
        "threshold": float(threshold),
        "veto_threshold": float(veto_threshold),
        "strong_threshold": float(strong_threshold),
        "validation": validation,
        "trained_at": trained_at,
    }


def load_bundle(path: Path) -> dict[str, Any]:
    """Read and check a model bundle. Raises FileNotFoundError or SplitterModelError (old version, unknown
    feature names, unreadable file)."""
    if not path.is_file():
        raise FileNotFoundError(f"splitter model not found: {path}")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # any unpickling problem means the file is unusable
        raise SplitterModelError(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    check_bundle(bundle)
    return bundle


def check_bundle(bundle: Any) -> None:
    if not isinstance(bundle, dict) or bundle.get("version") != MODEL_VERSION:
        version = bundle.get("version") if isinstance(bundle, dict) else None
        raise SplitterModelError(
            f"model version {version} is not {MODEL_VERSION}; retrain with train-splitter"
        )
    names = list(bundle.get("feature_names") or [])
    if not names or any(name not in ALL_FEATURES for name in names):
        raise SplitterModelError("model feature names are unknown to this code; retrain with train-splitter")
    if "tfidf_cosine" in names and bundle.get("vectorizer") is None:
        raise SplitterModelError("model uses tfidf_cosine but has no vectoriser; retrain with train-splitter")


class PairwiseSplitter:
    method = "pairwise"

    def __init__(
        self, vectorizer: Any, model: Any, threshold: float, feature_names: Sequence[str] = BASE_FEATURES
    ) -> None:
        self.vectorizer = vectorizer
        self.model = model
        self.threshold = threshold
        self.feature_names = tuple(feature_names)

    @classmethod
    def from_bundle(cls, bundle: Any) -> PairwiseSplitter:
        check_bundle(bundle)
        return cls(bundle["vectorizer"], bundle["model"], float(bundle["threshold"]), bundle["feature_names"])

    @classmethod
    def load(cls, path: Path) -> PairwiseSplitter:
        """Load a bundle written by train_splitter. Raises FileNotFoundError or SplitterModelError."""
        return cls.from_bundle(load_bundle(path))

    def boundary_scores(self, pages: Sequence[PageFeatures]) -> np.ndarray:
        """Probability that page i starts a document, for pages 1..n-1."""
        if len(pages) < 2:
            return np.zeros(0)
        return self.model.predict_proba(pair_matrix(pages, self.vectorizer, self.feature_names))[:, 1]

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        scores = self.boundary_scores(pages)
        starts = [i + 1 for i, score in enumerate(scores) if score >= self.threshold]
        return normalise_starts(starts, len(pages))
