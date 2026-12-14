"""Classify split documents by filing type: word + character TF-IDF feeding a logistic regression.

The input is the page text of the document's first 2 pages and its last page, never a filename. Training and
inference build that text with the same functions (classifier_pages, document_text, page text from
quorum.pdfutils.pages), so they see the same input.
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from quorum.config import Settings
from quorum.fileio import write_atomic
from quorum.pdfutils.pages import page_features_from_dict

CLASSES: tuple[str, ...] = (
    "10-K",
    "10-Q",
    "8-K",
    "EX-10",
    "EX-21",
    "EX-23",
    "EX-31",
    "EX-32",
    "EX-99",
    "OTHER",
)
OTHER = "OTHER"
MODEL_VERSION = 1
MODEL_FILENAME = "doc_classifier.joblib"
MAX_WORD_FEATURES = 20000
MAX_CHAR_FEATURES = 50000
MAX_ITER = 2000
PAGE_SEPARATOR = "\n\n"

_EXHIBIT = re.compile(r"^EX-(\d+)")


class ClassifierModelError(RuntimeError):
    """The classifier model file exists but cannot be used."""


def normalise_type(raw: str | None) -> str:
    """SEC TYPE -> one of CLASSES. 10-K / 10-Q / 8-K exactly; EX-<n> with any suffix (EX-31.1, EX-10.14.6) ->
    EX-<n> when that is a class; anything else (10-K/A, EX-4, EX-19, EX-97, empty) -> OTHER."""
    value = (raw or "").strip().upper()
    if value in ("10-K", "10-Q", "8-K"):
        return value
    match = _EXHIBIT.match(value)
    if match:
        base = f"EX-{int(match.group(1))}"
        if base in CLASSES:
            return base
    return OTHER


def classifier_pages(page_count: int) -> list[int]:
    """0-based pages the classifier reads: the first 2 and the last."""
    if page_count <= 0:
        return []
    return sorted({0, 1, page_count - 1} & set(range(page_count)))


def document_text(page_texts: Sequence[str]) -> str:
    """The classifier input from all page texts of one document (only the chosen pages are used)."""
    return PAGE_SEPARATOR.join(page_texts[i] for i in classifier_pages(len(page_texts)))


def read_document_text(pdf_path: Path) -> str:
    """document_text of a PDF, reading only the chosen pages."""
    with pymupdf.open(pdf_path) as doc:
        chosen = classifier_pages(doc.page_count)
        texts = {i: page_features_from_dict(i, doc[i].get_text("dict")).text for i in chosen}
    return PAGE_SEPARATOR.join(texts[i] for i in chosen)


def needs_review(confidence: float, threshold: float) -> bool:
    """A prediction whose top class probability is below the threshold goes to review."""
    return confidence < threshold


def build_features() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), max_features=MAX_WORD_FEATURES, sublinear_tf=True, dtype=np.float32
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=MAX_CHAR_FEATURES,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def build_model(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, class_weight="balanced", max_iter=MAX_ITER)


def build_pipeline(c: float) -> Pipeline:
    return Pipeline([("features", build_features()), ("model", build_model(c))])


@dataclass
class DocClassifier:
    pipeline: Pipeline
    c: float
    trained_at: str = ""

    def predict(self, text: str) -> tuple[str, float]:
        """(class, top class probability)."""
        probs = self.pipeline.predict_proba([text])[0]
        best = int(np.argmax(probs))
        return str(self.pipeline.classes_[best]), float(probs[best])


def model_path(settings: Settings) -> Path:
    return settings.paths.models_dir / MODEL_FILENAME


def save_bundle(
    path: Path, pipeline: Pipeline, c: float, trained_at: str, validation: dict[str, Any]
) -> None:
    bundle = {
        "version": MODEL_VERSION,
        "classes": list(CLASSES),
        "c": c,
        "pipeline": pipeline,
        "trained_at": trained_at,
        "validation": validation,
    }
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    write_atomic(path, buffer.getvalue())


def load_bundle(path: Path) -> dict[str, Any]:
    """Raises FileNotFoundError or ClassifierModelError (unreadable, another version, other classes)."""
    if not path.is_file():
        raise FileNotFoundError(f"classifier model not found: {path}; run train-classifier")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # any unpickling problem means the file is unusable
        raise ClassifierModelError(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    version = bundle.get("version") if isinstance(bundle, dict) else None
    if version != MODEL_VERSION:
        raise ClassifierModelError(f"classifier model version {version} is not {MODEL_VERSION}; retrain")
    if list(bundle.get("classes") or []) != list(CLASSES) or not isinstance(bundle.get("pipeline"), Pipeline):
        raise ClassifierModelError("classifier model classes differ from this code; retrain")
    return bundle


def load_classifier(settings: Settings) -> DocClassifier:
    bundle = load_bundle(model_path(settings))
    return DocClassifier(bundle["pipeline"], float(bundle["c"]), str(bundle.get("trained_at", "")))
