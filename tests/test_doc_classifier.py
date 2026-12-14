"""Tests for quorum.classify.doc_classifier: type normalisation, input pages, the review rule and the bundle."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from quorum.classify.doc_classifier import (
    CLASSES,
    ClassifierModelError,
    DocClassifier,
    build_pipeline,
    classifier_pages,
    document_text,
    load_bundle,
    load_classifier,
    model_path,
    needs_review,
    normalise_type,
    read_document_text,
    save_bundle,
)
from quorum.config import Settings
from split_support import write_pdf


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10-K", "10-K"),
        ("10-Q", "10-Q"),
        ("8-K", "8-K"),
        (" 10-k ", "10-K"),
        ("10-K/A", "OTHER"),
        ("10-Q/A", "OTHER"),
        ("EX-31.1", "EX-31"),
        ("EX-32.2", "EX-32"),
        ("EX-10.14.6", "EX-10"),
        ("ex-99.1", "EX-99"),
        ("EX-99.1A", "EX-99"),
        ("EX-21", "EX-21"),
        ("EX-23.1", "EX-23"),
        ("EX-4.1", "OTHER"),
        ("EX-19", "OTHER"),
        ("EX-97.1", "OTHER"),
        ("EX-101.INS", "OTHER"),
        ("EX-310", "OTHER"),
        ("", "OTHER"),
        (None, "OTHER"),
    ],
)
def test_normalise_type(raw: str | None, expected: str) -> None:
    assert normalise_type(raw) == expected


def test_classes_are_the_ten_types() -> None:
    assert len(CLASSES) == 10 and "OTHER" in CLASSES


@pytest.mark.parametrize(
    ("pages", "expected"), [(0, []), (1, [0]), (2, [0, 1]), (3, [0, 1, 2]), (10, [0, 1, 9])]
)
def test_classifier_pages_first_two_and_last(pages: int, expected: list[int]) -> None:
    assert classifier_pages(pages) == expected


def test_document_text_joins_the_chosen_pages() -> None:
    assert document_text(["a", "b", "c", "d"]) == "a\n\nb\n\nd"
    assert document_text([]) == ""


def test_read_document_text_reads_only_the_chosen_pages(tmp_path: Path) -> None:
    names = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO"]
    pdf = write_pdf(tmp_path / "doc.pdf", [[(name, 12.0)] for name in names])
    assert read_document_text(pdf) == "ALPHA\n\nBRAVO\n\nECHO"


@pytest.mark.parametrize(("confidence", "expected"), [(0.59, True), (0.6, False), (0.61, False), (0.0, True)])
def test_needs_review_below_threshold(confidence: float, expected: bool) -> None:
    assert needs_review(confidence, 0.6) is expected


TEXTS = {
    "10-K": "SECURITIES AND EXCHANGE COMMISSION FORM 10-K annual report fiscal year",
    "EX-31": "CERTIFICATION PURSUANT TO SECTION 302 I have reviewed this report",
    "EX-21": "SUBSIDIARIES OF THE REGISTRANT jurisdiction of incorporation",
}


def tiny_pipeline():
    texts, labels = [], []
    for label, text in TEXTS.items():
        for i in range(4):
            texts.append(f"{text} company {i}")
            labels.append(label)
    return build_pipeline(10.0).fit(texts, labels)


def test_tiny_pipeline_predicts_obvious_texts() -> None:
    classifier = DocClassifier(tiny_pipeline(), 10.0)
    label, confidence = classifier.predict("FORM 10-K annual report SECURITIES AND EXCHANGE COMMISSION")
    assert label == "10-K" and 0 < confidence <= 1
    assert classifier.predict("I have reviewed this report CERTIFICATION")[0] == "EX-31"


def test_bundle_round_trip(sec_settings: Settings) -> None:
    path = model_path(sec_settings)
    save_bundle(path, tiny_pipeline(), 10.0, "2026-01-01T00:00:00+00:00", {"accuracy": 1.0})
    classifier = load_classifier(sec_settings)
    assert classifier.c == 10.0 and classifier.trained_at == "2026-01-01T00:00:00+00:00"
    assert classifier.predict("SUBSIDIARIES OF THE REGISTRANT")[0] == "EX-21"


def test_missing_model_raises_file_not_found(sec_settings: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="train-classifier"):
        load_classifier(sec_settings)


def test_other_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.joblib"
    joblib.dump({"version": 99}, path)
    with pytest.raises(ClassifierModelError, match="version 99"):
        load_bundle(path)


def test_unreadable_model_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.joblib"
    path.write_bytes(b"not a pickle")
    with pytest.raises(ClassifierModelError, match="cannot read"):
        load_bundle(path)


def test_other_classes_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.joblib"
    joblib.dump({"version": 1, "classes": ["10-K"], "pipeline": tiny_pipeline(), "c": 1.0}, path)
    with pytest.raises(ClassifierModelError, match="classes"):
        load_bundle(path)
