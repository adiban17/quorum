"""Evaluate the saved document classifier on the test split's true documents; writes reports/classify_eval.json.

True boundaries, so this measures the classifier alone, not splitter + classifier. For reporting only: nothing
is tuned from it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from quorum.classify.doc_classifier import CLASSES, ClassifierModelError, load_bundle, model_path
from quorum.config import Settings
from quorum.eval.metrics import classification_summary
from quorum.eval.split_data import ProgressFn
from quorum.eval.train_classifier import format_summary_lines, true_documents
from quorum.fileio import write_atomic
from quorum.simulator.files import DatasetError
from quorum.simulator.packets import SPLIT_TEST

logger = logging.getLogger(__name__)

EVAL_REPORT_NAME = "classify_eval.json"


@dataclass
class ClassifyEvalResult:
    trained_at: str = ""
    c: float = 0.0
    duplicates: int = 0
    summary: dict[str, Any] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)
    report_path: str = ""


def eval_classify(settings: Settings, progress: ProgressFn | None = None) -> ClassifyEvalResult:
    """Raises DatasetError for a missing manifest or a missing / unusable model."""
    try:
        bundle = load_bundle(model_path(settings))
    except (FileNotFoundError, ClassifierModelError) as exc:
        raise DatasetError(f"eval-classify: {exc}") from exc
    data = true_documents(settings, SPLIT_TEST, progress, keep_going=True)
    pipeline = bundle["pipeline"]
    truth = [d.label for d in data.docs]
    labels: list[str] = []
    confidence: list[float] = []
    if data.docs:
        probs = pipeline.predict_proba([d.text for d in data.docs])
        best = probs.argmax(axis=1)
        labels = [str(pipeline.classes_[b]) for b in best]
        confidence = [float(probs[i, b]) for i, b in enumerate(best)]
    summary = classification_summary(truth, labels, CLASSES, confidence, settings.classify.review_confidence)
    result = ClassifyEvalResult(
        trained_at=str(bundle.get("trained_at", "")),
        c=float(bundle["c"]),
        duplicates=data.duplicates,
        summary=summary,
        errors=data.errors,
    )
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_trained_at": result.trained_at,
        "c": result.c,
        "duplicates_dropped": result.duplicates,
        "test": summary,
        "errors": [{"packet_id": p, "message": m} for p, m in result.errors],
    }
    path = settings.project_root / "reports" / EVAL_REPORT_NAME
    write_atomic(path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    result.report_path = str(path)
    return result


def format_classify_eval(result: ClassifyEvalResult) -> list[str]:
    lines = [f"eval-classify: model trained {result.trained_at}, C={result.c:g}"]
    lines += format_summary_lines(result.summary, "test")
    lines += [f"  unreadable packets: {p}: {m}" for p, m in result.errors]
    lines.append(f"  report: {result.report_path}")
    return lines
