"""Hybrid splitter: the rules propose starts, the pairwise model vetoes weak ones and adds confident ones.

Page i starts a document when (the rules say so and p_i >= veto_threshold) or p_i >= strong_threshold,
where p_i is the pairwise probability. Both thresholds are tuned by train-splitter and saved in the bundle.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from quorum.pdfutils.pages import PageFeatures
from quorum.split.base import normalise_starts
from quorum.split.pairwise import PairwiseSplitter, check_bundle, load_bundle
from quorum.split.rules import RulesSplitter


def hybrid_starts(
    rules_starts: Iterable[int], probs: Sequence[float] | np.ndarray, veto: float, strong: float
) -> list[int]:
    """probs[i - 1] is the probability that page i starts a document (pages 1..n-1, n = len(probs) + 1)."""
    rules = set(rules_starts)
    starts = [i for i, p in enumerate(probs, start=1) if (i in rules and p >= veto) or p >= strong]
    return normalise_starts(starts, len(probs) + 1)


class HybridSplitter:
    method = "hybrid"

    def __init__(self, pairwise: PairwiseSplitter, veto_threshold: float, strong_threshold: float) -> None:
        self.pairwise = pairwise
        self.rules = RulesSplitter()
        self.veto_threshold = veto_threshold
        self.strong_threshold = strong_threshold

    @classmethod
    def from_bundle(cls, bundle: Any) -> HybridSplitter:
        check_bundle(bundle)
        return cls(
            PairwiseSplitter.from_bundle(bundle),
            float(bundle["veto_threshold"]),
            float(bundle["strong_threshold"]),
        )

    @classmethod
    def load(cls, path: Path) -> HybridSplitter:
        """Raises FileNotFoundError or SplitterModelError, like PairwiseSplitter.load."""
        return cls.from_bundle(load_bundle(path))

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        if len(pages) < 2:
            return normalise_starts([], len(pages))
        probs = self.pairwise.boundary_scores(pages)
        return hybrid_starts(
            self.rules.predict_starts(pages), probs, self.veto_threshold, self.strong_threshold
        )
