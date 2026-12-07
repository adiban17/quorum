"""Evaluation metrics for splitting, classification, extraction and routing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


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
