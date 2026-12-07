"""Train the pairwise splitter from the train split of the manifest and save models/splitter.joblib.

Companies, not packets, are held out for validation (grouped and seeded), so the tuned threshold is measured
on companies the model never saw. After tuning, the vectoriser and classifier are refit on all train packets.
"""

from __future__ import annotations

import io
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from quorum.config import Settings
from quorum.eval.metrics import BoundaryCounts, boundary_counts, prf
from quorum.eval.split_data import EvalPacket, ProgressFn, features_for, load_split_packets
from quorum.fileio import write_atomic
from quorum.pdfutils.pages import PageFeatures
from quorum.simulator.files import DatasetError
from quorum.simulator.packets import SPLIT_TRAIN
from quorum.split.pairwise import FEATURE_NAMES, make_bundle, model_path, pair_matrix

logger = logging.getLogger(__name__)

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
MAX_TFIDF_FEATURES = 20000


@dataclass
class SplitScores:
    packets: int = 0
    pages: int = 0
    companies: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0


@dataclass
class TrainResult:
    threshold: float = 0.5
    train: SplitScores = field(default_factory=SplitScores)  # fit set, scored at the threshold
    validation: SplitScores = field(default_factory=SplitScores)
    final_packets: int = 0
    final_pages: int = 0
    model_path: str = ""


def holdout_companies(packets: Sequence[EvalPacket], fraction: float, seed: int) -> set[str]:
    """Shuffle the sorted train companies with Random(seed); hold out the first max(1, round(fraction * n)),
    always leaving at least one company to fit."""
    companies = sorted({c for p in packets for c in p.companies})
    if len(companies) < 2:
        raise DatasetError(f"train-splitter needs at least 2 train companies, found {len(companies)}")
    random.Random(seed).shuffle(companies)
    n_holdout = min(len(companies) - 1, max(1, round(fraction * len(companies))))
    return set(companies[:n_holdout])


def partition(packets: Sequence[EvalPacket], held_out: set[str]) -> tuple[list[EvalPacket], list[EvalPacket]]:
    """(fit, validation). A packet with any held-out company is validation, so no held-out page is fitted."""
    fit = [p for p in packets if not held_out.intersection(p.companies)]
    validation = [p for p in packets if held_out.intersection(p.companies)]
    return fit, validation


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        sublinear_tf=True, max_features=MAX_TFIDF_FEATURES, stop_words="english", dtype=np.float32
    )


def labels(packet: EvalPacket) -> np.ndarray:
    """1 where page i (i = 1..n-1) starts a document."""
    starts = set(packet.true_starts)
    return np.asarray([int(i in starts) for i in range(1, packet.page_count)], dtype=int)


def _design(
    packets: Sequence[EvalPacket], features: dict[str, list[PageFeatures]], vectorizer: TfidfVectorizer
) -> tuple[np.ndarray, np.ndarray]:
    xs = [pair_matrix(features[p.packet_id], vectorizer) for p in packets]
    ys = [labels(p) for p in packets]
    for packet, x, y in zip(packets, xs, ys, strict=True):
        if len(x) != len(y):
            raise DatasetError(
                f"{packet.packet_id}: PDF has {len(x) + 1} pages but the manifest says {packet.page_count}"
            )
    width = len(FEATURE_NAMES)
    return (np.vstack(xs) if xs else np.zeros((0, width))), (np.concatenate(ys) if ys else np.zeros(0, int))


def fit(
    packets: Sequence[EvalPacket], features: dict[str, list[PageFeatures]], seed: int
) -> tuple[TfidfVectorizer, GradientBoostingClassifier]:
    vectorizer = make_vectorizer()
    texts = [page.text for p in packets for page in features[p.packet_id]]
    if not any(t.strip() for t in texts):
        raise DatasetError("train-splitter: the training pages have no text")
    vectorizer.fit(texts)
    x, y = _design(packets, features, vectorizer)
    if len(set(y.tolist())) < 2:
        raise DatasetError(
            "train-splitter needs both boundary and non-boundary pages in the training packets"
        )
    model = GradientBoostingClassifier(random_state=seed)
    model.fit(x, y)
    return vectorizer, model


def packet_scores(
    packets: Sequence[EvalPacket],
    features: dict[str, list[PageFeatures]],
    vectorizer: TfidfVectorizer,
    model: GradientBoostingClassifier,
) -> list[np.ndarray]:
    """Boundary probability of pages 1..n-1, one array per packet."""
    result = []
    for packet in packets:
        x = pair_matrix(features[packet.packet_id], vectorizer)
        result.append(model.predict_proba(x)[:, 1] if len(x) else np.zeros(0))
    return result


def counts_at(
    packets: Sequence[EvalPacket], scores: Sequence[np.ndarray], threshold: float
) -> BoundaryCounts:
    total = BoundaryCounts()
    for packet, packet_scores_ in zip(packets, scores, strict=True):
        pred = [0] + [i + 1 for i, s in enumerate(packet_scores_) if s >= threshold]
        total.add(boundary_counts(packet.true_starts, pred))
    return total


def tune_threshold(packets: Sequence[EvalPacket], scores: Sequence[np.ndarray]) -> float:
    """The THRESHOLDS value with the best micro boundary F1; ties go to the value closest to 0.5."""
    best = max(THRESHOLDS, key=lambda t: (prf(counts_at(packets, scores, float(t)))[2], -abs(float(t) - 0.5)))
    return float(best)


def _scores(packets: Sequence[EvalPacket], scores: Sequence[np.ndarray], threshold: float) -> SplitScores:
    precision, recall, f1 = prf(counts_at(packets, scores, threshold))
    return SplitScores(
        packets=len(packets),
        pages=sum(p.page_count for p in packets),
        companies=len({c for p in packets for c in p.companies}),
        precision=precision,
        recall=recall,
        f1=f1,
    )


def train_splitter(settings: Settings, progress: ProgressFn | None = None) -> TrainResult:
    """Fit on train companies minus a held-out group, tune the threshold on the held-out group, refit on all
    train packets and save the bundle to models_dir/splitter.joblib. Raises DatasetError."""
    packets = load_split_packets(settings, SPLIT_TRAIN)
    if not packets:
        raise DatasetError("train-splitter: the manifest has no train packets")
    seed = settings.dataset.seed
    features = features_for(settings, packets, progress)

    held_out = holdout_companies(packets, settings.split.validation_fraction, seed)
    fit_set, validation = partition(packets, held_out)
    if not fit_set:
        raise DatasetError("train-splitter: every train packet includes a held-out company; nothing to fit")
    logger.info(
        "train-splitter: %d fit packets, %d validation packets (%d held-out companies)",
        len(fit_set),
        len(validation),
        len(held_out),
    )
    vectorizer, model = fit(fit_set, features, seed)
    fit_scores = packet_scores(fit_set, features, vectorizer, model)
    validation_scores = packet_scores(validation, features, vectorizer, model)
    threshold = tune_threshold(validation, validation_scores) if validation else 0.5

    result = TrainResult(
        threshold=threshold,
        train=_scores(fit_set, fit_scores, threshold),
        validation=_scores(validation, validation_scores, threshold),
    )

    vectorizer, model = fit(packets, features, seed)
    bundle = make_bundle(vectorizer, model, threshold, datetime.now(UTC).isoformat(timespec="seconds"))
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    path = model_path(settings)
    write_atomic(path, buffer.getvalue())
    result.final_packets = len(packets)
    result.final_pages = sum(p.page_count for p in packets)
    result.model_path = str(path)
    logger.info("train-splitter: saved %s (threshold %.2f)", path, threshold)
    return result


def format_train_result(result: TrainResult) -> list[str]:
    lines = [f"train-splitter: threshold {result.threshold:.2f}, model {result.model_path}"]
    for name, s in (("train", result.train), ("validation", result.validation)):
        lines.append(
            f"  {name:<10} {s.packets:>5} packets {s.pages:>7,} pages {s.companies:>4} companies  "
            f"P {s.precision:.3f}  R {s.recall:.3f}  F1 {s.f1:.3f}"
        )
    lines.append(f"  final model refit on {result.final_packets} packets, {result.final_pages:,} pages")
    return lines
