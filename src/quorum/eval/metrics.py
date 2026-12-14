"""Evaluation metrics for splitting, classification, extraction and routing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from quorum.split.base import starts_to_ranges


@dataclass
class BoundaryCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: BoundaryCounts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    @property
    def errors(self) -> int:
        return self.fp + self.fn


def boundary_counts(true_starts: Iterable[int], pred_starts: Iterable[int]) -> BoundaryCounts:
    """Boundaries are the starts except page 0 (which always starts a document)."""
    truth = {s for s in true_starts if s != 0}
    pred = {s for s in pred_starts if s != 0}
    return BoundaryCounts(tp=len(truth & pred), fp=len(pred - truth), fn=len(truth - pred))


def prf(counts: BoundaryCounts) -> tuple[float, float, float]:
    """Precision, recall, F1.

    Nothing predicted -> precision 1; nothing to find -> recall 1; F1 is 0 when P + R = 0.
    """
    precision = counts.tp / (counts.tp + counts.fp) if counts.tp + counts.fp else 1.0
    recall = counts.tp / (counts.tp + counts.fn) if counts.tp + counts.fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def exact_matches(true_ranges: Sequence[tuple[int, int]], pred_ranges: Sequence[tuple[int, int]]) -> int:
    """How many true documents were predicted with both the same start and the same end."""
    predicted = set(pred_ranges)
    return sum(1 for r in true_ranges if r in predicted)


@dataclass
class SplitTally:
    """Running split metrics over packets: micro boundary counts and exact document matches."""

    packets: int = 0
    counts: BoundaryCounts = field(default_factory=BoundaryCounts)
    true_docs: int = 0
    exact: int = 0

    def add(
        self, true_ranges: Sequence[tuple[int, int]], pred_starts: Sequence[int], page_count: int
    ) -> BoundaryCounts:
        counts = boundary_counts([start for start, _end in true_ranges], pred_starts)
        self.packets += 1
        self.counts.add(counts)
        self.true_docs += len(true_ranges)
        self.exact += exact_matches(true_ranges, starts_to_ranges(pred_starts, page_count))
        return counts

    def summary(self) -> dict[str, float]:
        precision, recall, f1 = prf(self.counts)
        return {
            "packets": self.packets,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "exact_match": round(self.exact / self.true_docs, 4) if self.true_docs else 0.0,
        }


def split_summary(
    items: Iterable[tuple[str, Sequence[tuple[int, int]], Sequence[int], int]],
) -> dict[str, dict]:
    """{"overall": ..., "by_kind": {kind: ...}} from (kind, true ranges, predicted starts, page count)."""
    overall = SplitTally()
    by_kind: dict[str, SplitTally] = {}
    for kind, true_ranges, pred_starts, page_count in items:
        overall.add(true_ranges, pred_starts, page_count)
        by_kind.setdefault(kind, SplitTally()).add(true_ranges, pred_starts, page_count)
    return {"overall": overall.summary(), "by_kind": {k: by_kind[k].summary() for k in sorted(by_kind)}}


TOP_CONFUSIONS = 5


def classification_summary(
    truth: Sequence[str],
    pred: Sequence[str],
    labels: Sequence[str],
    confidence: Sequence[float] | None = None,
    review_threshold: float | None = None,
) -> dict[str, Any]:
    """Accuracy, macro-F1 (over the labels present in truth or pred), per-class P/R/F1/support, the confusion
    matrix (rows = truth, columns = pred, in labels order) and the largest off-diagonal cells. With confidence
    and review_threshold, also how many documents fall below it and the accuracy on each side."""
    n = len(truth)
    if n == 0:
        return {"documents": 0, "accuracy": 0.0, "macro_f1": 0.0}
    present = [label for label in labels if label in set(truth) | set(pred)]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=list(labels), zero_division=0
    )
    matrix = confusion_matrix(truth, pred, labels=list(labels))
    confusions = sorted(
        (
            {"true": labels[i], "predicted": labels[j], "count": int(matrix[i, j])}
            for i in range(len(labels))
            for j in range(len(labels))
            if i != j and matrix[i, j] > 0
        ),
        key=lambda c: (-c["count"], c["true"], c["predicted"]),
    )
    summary: dict[str, Any] = {
        "documents": n,
        "accuracy": round(sum(t == p for t, p in zip(truth, pred, strict=True)) / n, 4),
        "macro_f1": round(float(f1_score(truth, pred, labels=present, average="macro", zero_division=0)), 4),
        "per_class": [
            {
                "class": label,
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        ],
        "confusion": {"labels": list(labels), "matrix": matrix.tolist()},
        "top_confusions": confusions[:TOP_CONFUSIONS],
    }
    if confidence is not None and review_threshold is not None:
        low = [c < review_threshold for c in confidence]
        right = [t == p for t, p in zip(truth, pred, strict=True)]

        def accuracy(side: bool) -> float | None:
            hits = [r for r, flag in zip(right, low, strict=True) if flag == side]
            return round(sum(hits) / len(hits), 4) if hits else None

        summary["review"] = {
            "threshold": review_threshold,
            "below": sum(low),
            "below_share": round(sum(low) / n, 4),
            "accuracy_confident": accuracy(False),
            "accuracy_below": accuracy(True),
        }
    return summary
