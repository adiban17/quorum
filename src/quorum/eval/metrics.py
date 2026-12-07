"""Evaluation metrics for splitting, classification, extraction and routing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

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
