"""Train the pairwise splitter, choose its feature set and tune the hybrid, all on out-of-fold predictions.

Validation is grouped by company and stratified by sector (splits.jsonl): train companies are dealt into
split.cv_folds folds. In fold k a packet is fitted only if none of its companies is in fold k, and it is
scored only by the fold that holds all of its companies; bundles whose companies sit in different folds are
never scored. So no packet is scored by a model that saw one of its companies. Every choice (feature variant,
pairwise threshold, hybrid thresholds, recommended method) is made on those out-of-fold (OOF) scores; the
chosen variant is then refit on every train packet and saved.
"""

from __future__ import annotations

import io
import json
import logging
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from quorum.config import Settings
from quorum.eval.metrics import BoundaryCounts, prf, split_summary
from quorum.eval.split_data import EvalPacket, ProgressFn, features_for, load_split_packets
from quorum.fileio import write_atomic
from quorum.pdfutils.pages import PageFeatures
from quorum.simulator.files import DatasetError, require_jsonl
from quorum.simulator.packets import SPLIT_FIELDS, SPLIT_TRAIN, UNKNOWN_SECTOR, splits_path
from quorum.split.base import normalise_starts
from quorum.split.hybrid import hybrid_starts
from quorum.split.pairwise import (
    ALL_FEATURES,
    BASELINE,
    COMPANY_FEATURES,
    STYLE_FEATURES,
    Variant,
    adjacent_cosines,
    columns,
    make_bundle,
    model_path,
    pair_table,
    rules_start_flags,
)

logger = logging.getLogger(__name__)

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
VETO_GRID = np.round(np.arange(0.00, 0.501, 0.01), 2)
STRONG_GRID = np.round(np.arange(0.80, 0.991, 0.01), 2)
MAX_TFIDF_FEATURES = 20000
ABLATION_NAME = "split_ablation.json"
OOF_FILENAME = "splitter_oof.joblib"  # next to the model: OOF probabilities for diagnose-split --oof
TFIDF_COLUMN = ALL_FEATURES.index("tfidf_cosine")

VARIANTS: tuple[Variant, ...] = (
    BASELINE,
    Variant("a_no_company", drop=COMPANY_FEATURES),
    Variant("b_context", context=True),
    Variant("c_balanced", balanced=True),
    Variant("d_no_style", drop=STYLE_FEATURES),
)
METHOD_ORDER = ("rules", "pairwise", "hybrid")  # tie-break for the recommendation: simplest first

LogFn = Callable[[str], None]


# --------------------------------------------------------------------------- data


@dataclass
class TrainData:
    """Train packets with everything that does not depend on a fold: page features, the ALL_FEATURES table
    (tfidf_cosine left at 0), labels and the rules' start flags, all for pages 1..n-1."""

    packets: list[EvalPacket]
    features: dict[str, list[PageFeatures]]
    tables: dict[str, np.ndarray] = field(default_factory=dict)
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    rules: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def build(cls, packets: list[EvalPacket], features: dict[str, list[PageFeatures]]) -> TrainData:
        data = cls(packets, features)
        for packet in packets:
            pages = features[packet.packet_id]
            if len(pages) != packet.page_count:
                raise DatasetError(
                    f"{packet.packet_id}: PDF has {len(pages)} pages, the manifest says {packet.page_count}"
                )
            data.tables[packet.packet_id] = pair_table(pages)
            data.labels[packet.packet_id] = labels(packet)
            data.rules[packet.packet_id] = np.asarray(rules_start_flags(pages)[1:], dtype=bool)
        return data

    def matrix(self, packet: EvalPacket, variant: Variant, vectorizer: TfidfVectorizer | None) -> np.ndarray:
        table = self.tables[packet.packet_id]
        if variant.uses_tfidf and vectorizer is not None and len(table):
            table = table.copy()
            table[:, TFIDF_COLUMN] = adjacent_cosines(self.features[packet.packet_id], vectorizer)
        return table[:, columns(variant.feature_names)]


def labels(packet: EvalPacket) -> np.ndarray:
    """1 where page i (i = 1..n-1) starts a document."""
    starts = set(packet.true_starts)
    return np.asarray([int(i in starts) for i in range(1, packet.page_count)], dtype=int)


def oof_path(settings: Settings) -> Path:
    return settings.paths.models_dir / OOF_FILENAME


def company_sectors(settings: Settings) -> dict[str, str]:
    """ticker -> sector from splits.jsonl (missing sector = Unknown)."""
    rows = require_jsonl(splits_path(settings), SPLIT_FIELDS, "packets")
    return {row["ticker"]: row["sector"] or UNKNOWN_SECTOR for row in rows}


# --------------------------------------------------------------------------- folds


def company_folds(companies: Iterable[str], sectors: dict[str, str], k: int, seed: int) -> dict[str, int]:
    """ticker -> fold. Per sector (sorted), the sorted tickers are shuffled with Random(seed) and dealt
    round-robin with one counter across sectors, so every fold gets a mix of sectors.
    Uses min(k, companies) folds; needs at least 2 companies."""
    tickers = sorted(set(companies))
    if len(tickers) < 2:
        raise DatasetError(f"train-splitter needs at least 2 train companies, found {len(tickers)}")
    k = min(k, len(tickers))
    by_sector: dict[str, list[str]] = defaultdict(list)
    for ticker in tickers:
        by_sector[sectors.get(ticker) or UNKNOWN_SECTOR].append(ticker)
    rng = random.Random(seed)
    folds: dict[str, int] = {}
    counter = 0
    for sector in sorted(by_sector):
        members = sorted(by_sector[sector])
        rng.shuffle(members)
        for ticker in members:
            folds[ticker] = counter % k
            counter += 1
    return folds


@dataclass(frozen=True)
class FoldPlan:
    folds: dict[str, int]  # ticker -> fold

    @property
    def k(self) -> int:
        return max(self.folds.values()) + 1

    def fit_packets(self, packets: Sequence[EvalPacket], fold: int) -> list[EvalPacket]:
        """Packets with none of their companies in the fold."""
        return [p for p in packets if all(self.folds[c] != fold for c in p.companies)]

    def scored_packets(self, packets: Sequence[EvalPacket], fold: int) -> list[EvalPacket]:
        """Packets with all of their companies in the fold."""
        return [p for p in packets if all(self.folds[c] == fold for c in p.companies)]

    def excluded(self, packets: Sequence[EvalPacket]) -> list[EvalPacket]:
        """Bundles whose companies sit in different folds: never scored out of fold."""
        return [p for p in packets if len({self.folds[c] for c in p.companies}) > 1]


# --------------------------------------------------------------------------- fitting


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        sublinear_tf=True, max_features=MAX_TFIDF_FEATURES, stop_words="english", dtype=np.float32
    )


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """n / (2 * count of the row's class), so both classes weigh the same in total."""
    counts = np.bincount(y, minlength=2).astype(float)
    return len(y) / (2 * counts[y])


def fit_variant(
    data: TrainData, packets: Sequence[EvalPacket], variant: Variant, seed: int
) -> tuple[TfidfVectorizer | None, GradientBoostingClassifier]:
    vectorizer = None
    if variant.uses_tfidf:
        texts = [page.text for p in packets for page in data.features[p.packet_id]]
        if not any(t.strip() for t in texts):
            raise DatasetError("train-splitter: the training pages have no text")
        vectorizer = make_vectorizer().fit(texts)
    x = np.vstack([data.matrix(p, variant, vectorizer) for p in packets])
    y = np.concatenate([data.labels[p.packet_id] for p in packets])
    if len(set(y.tolist())) < 2:
        raise DatasetError(
            "train-splitter needs both boundary and non-boundary pages in the training packets"
        )
    model = GradientBoostingClassifier(random_state=seed)
    model.fit(x, y, sample_weight=balanced_weights(y) if variant.balanced else None)
    return vectorizer, model


def oof_probabilities(data: TrainData, plan: FoldPlan, variant: Variant, seed: int) -> dict[str, np.ndarray]:
    """Out-of-fold boundary probabilities (pages 1..n-1) for every packet scored by some fold."""
    probs: dict[str, np.ndarray] = {}
    for fold in range(plan.k):
        scored = plan.scored_packets(data.packets, fold)
        if not scored:
            continue
        vectorizer, model = fit_variant(data, plan.fit_packets(data.packets, fold), variant, seed)
        for packet in scored:
            x = data.matrix(packet, variant, vectorizer)
            probs[packet.packet_id] = model.predict_proba(x)[:, 1] if len(x) else np.zeros(0)
    return probs


# --------------------------------------------------------------------------- tuning


def _f1(truth: np.ndarray, pred: np.ndarray) -> float:
    counts = BoundaryCounts(
        tp=int(np.sum(truth & pred)), fp=int(np.sum(~truth & pred)), fn=int(np.sum(truth & ~pred))
    )
    return prf(counts)[2]


def tune_threshold(truth: np.ndarray, probs: np.ndarray) -> float:
    """The THRESHOLDS value with the best micro boundary F1; ties go to the value closest to 0.5.
    truth (bool) and probs are the concatenated pages 1..n-1 of the scored packets."""
    best = max(THRESHOLDS, key=lambda t: (_f1(truth, probs >= t), -abs(float(t) - 0.5)))
    return float(best)


def tune_hybrid(truth: np.ndarray, probs: np.ndarray, rules: np.ndarray) -> tuple[float, float]:
    """(veto, strong) over VETO_GRID x STRONG_GRID with the best micro boundary F1 for
    (rules and p >= veto) or p >= strong. Ties go to the setting closest to the rules alone: higher strong,
    then lower veto."""
    best: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    for strong in STRONG_GRID:
        confident = probs >= strong
        for veto in VETO_GRID:
            key = (_f1(truth, (rules & (probs >= veto)) | confident), float(strong), -float(veto))
            best = max(best, key)
    return -best[2], best[1]


def _concat(packets: Sequence[EvalPacket], values: dict[str, np.ndarray]) -> np.ndarray:
    arrays = [values[p.packet_id] for p in packets]
    return np.concatenate(arrays) if arrays else np.zeros(0)


# --------------------------------------------------------------------------- scoring


def starts_from_mask(mask: np.ndarray, page_count: int) -> list[int]:
    """Starts from a boolean mask over pages 1..n-1 (page 0 always starts)."""
    return normalise_starts([int(i) + 1 for i in np.flatnonzero(mask)], page_count)


def method_starts(
    rules: np.ndarray, probs: np.ndarray, page_count: int, threshold: float, veto: float, strong: float
) -> dict[str, list[int]]:
    """Starts of rules, pairwise and hybrid from the rules mask and the probabilities of pages 1..n-1."""
    rules_starts = starts_from_mask(rules, page_count)
    return {
        "rules": rules_starts,
        "pairwise": starts_from_mask(probs >= threshold, page_count),
        "hybrid": hybrid_starts(rules_starts, probs, veto, strong),
    }


@dataclass
class VariantScore:
    variant: Variant
    threshold: float
    precision: float
    recall: float
    f1: float
    exact_match: float

    def row(self, chosen: bool) -> dict[str, Any]:
        return {
            "variant": self.variant.name,
            "features": len(self.variant.feature_names),
            "dropped": list(self.variant.drop),
            "context": self.variant.context,
            "balanced": self.variant.balanced,
            "threshold": self.threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "exact_match": self.exact_match,
            "chosen": chosen,
        }


def score_variant(
    data: TrainData, plan: FoldPlan, variant: Variant, seed: int
) -> tuple[VariantScore, dict[str, np.ndarray]]:
    """OOF probabilities of a variant, its tuned threshold and its OOF metrics at that threshold."""
    probs = oof_probabilities(data, plan, variant, seed)
    scored = [p for p in data.packets if p.packet_id in probs]
    threshold = tune_threshold(_concat(scored, data.labels).astype(bool), _concat(scored, probs))
    overall = split_summary(
        (p.kind, p.true_ranges, starts_from_mask(probs[p.packet_id] >= threshold, p.page_count), p.page_count)
        for p in scored
    )["overall"]
    score = VariantScore(
        variant, threshold, overall["precision"], overall["recall"], overall["f1"], overall["exact_match"]
    )
    return score, probs


def run_ablation(
    data: TrainData, plan: FoldPlan, seed: int, log: LogFn, variants: Sequence[Variant] = VARIANTS
) -> tuple[list[VariantScore], VariantScore, dict[str, np.ndarray]]:
    """Score every variant (the first is the baseline), then greedily combine the changes that beat the
    baseline (largest gain first, each kept only if OOF F1 improves). Returns all scores, the best one (ties
    keep the earlier, simpler variant) and its OOF probabilities."""
    scores: list[VariantScore] = []
    probs: dict[str, dict[str, np.ndarray]] = {}

    def score(variant: Variant) -> VariantScore:
        result, variant_probs = score_variant(data, plan, variant, seed)
        scores.append(result)
        probs[variant.name] = variant_probs
        log(
            f"train-splitter: variant {variant.name}: out-of-fold F1 {result.f1:.3f} "
            f"(P {result.precision:.3f}, R {result.recall:.3f}, threshold {result.threshold:.2f})"
        )
        return result

    baseline = variants[0]
    singles = {variant.name: score(variant) for variant in variants}
    gains = sorted(
        (v for v in variants[1:] if singles[v.name].f1 > singles[baseline.name].f1),
        key=lambda v: -singles[v.name].f1,
    )
    current, current_f1 = baseline, singles[baseline.name].f1
    for variant in gains:
        candidate = current.combine(variant)
        result = singles[candidate.name] if candidate.name in singles else score(candidate)
        if result.f1 > current_f1:
            current, current_f1 = candidate, result.f1
    best = max(scores, key=lambda s: s.f1)  # max keeps the first of equal values
    return scores, best, probs[best.variant.name]


# --------------------------------------------------------------------------- entry point


@dataclass
class TrainResult:
    folds: int = 0
    oof_packets: int = 0
    excluded_bundles: int = 0
    variants: list[dict[str, Any]] = field(default_factory=list)
    chosen_variant: str = ""
    threshold: float = 0.5
    veto_threshold: float = 0.0
    strong_threshold: float = 1.0
    methods: dict[str, Any] = field(default_factory=dict)  # validation (OOF) metrics per method
    recommended_method: str = "rules"
    final_packets: int = 0
    final_pages: int = 0
    model_path: str = ""
    oof_path: str = ""
    ablation_path: str = ""


def recommend(methods: dict[str, Any]) -> str:
    """Best OOF F1; ties go to the simpler method (rules, then pairwise, then hybrid)."""
    return max(METHOD_ORDER, key=lambda m: (methods[m]["overall"]["f1"], -METHOD_ORDER.index(m)))


def train_splitter(
    settings: Settings, progress: ProgressFn | None = None, log: LogFn | None = None
) -> TrainResult:
    """Cross-validate the variants, tune the pairwise and hybrid thresholds on OOF scores, report every method
    on the same OOF packets, refit the chosen variant on all train packets, and save the bundle and
    reports/split_ablation.json. Raises DatasetError."""
    log = log or logger.info
    packets = load_split_packets(settings, SPLIT_TRAIN)
    if not packets:
        raise DatasetError("train-splitter: the manifest has no train packets")
    seed = settings.dataset.seed
    sectors = company_sectors(settings)
    data = TrainData.build(packets, features_for(settings, packets, progress))

    companies = (c for p in packets for c in p.companies)
    plan = FoldPlan(company_folds(companies, sectors, settings.split.cv_folds, seed))
    excluded = plan.excluded(packets)
    log(
        f"train-splitter: {plan.k} company folds over {len(plan.folds)} companies; {len(excluded)} bundles "
        "span folds and are left out of out-of-fold scoring"
    )

    scores, best, probs = run_ablation(data, plan, seed, log)
    oof = [p for p in packets if p.packet_id in probs]
    if not oof:
        raise DatasetError("train-splitter: no packet could be scored out of fold")
    truth = _concat(oof, data.labels).astype(bool)
    veto, strong = tune_hybrid(truth, _concat(oof, probs), _concat(oof, data.rules).astype(bool))

    starts = {
        p.packet_id: method_starts(
            data.rules[p.packet_id], probs[p.packet_id], p.page_count, best.threshold, veto, strong
        )
        for p in oof
    }
    methods = {
        method: split_summary((p.kind, p.true_ranges, starts[p.packet_id][method], p.page_count) for p in oof)
        for method in METHOD_ORDER
    }
    recommended = recommend(methods)
    log(f"train-splitter: refitting {best.variant.name} on all {len(packets)} train packets")

    vectorizer, model = fit_variant(data, packets, best.variant, seed)
    validation = {"methods": methods, "recommended_method": recommended, "oof_packets": len(oof)}
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    bundle = make_bundle(
        best.variant, vectorizer, model, best.threshold, veto, strong, validation, trained_at
    )
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    path = model_path(settings)
    write_atomic(path, buffer.getvalue())
    sidecar = {
        "version": bundle["version"],
        "trained_at": trained_at,
        "variant": best.variant.to_dict(),
        "threshold": best.threshold,
        "veto_threshold": veto,
        "strong_threshold": strong,
        "probs": {p.packet_id: probs[p.packet_id] for p in oof},
    }
    buffer = io.BytesIO()
    joblib.dump(sidecar, buffer)
    write_atomic(oof_path(settings), buffer.getvalue())

    result = TrainResult(
        folds=plan.k,
        oof_packets=len(oof),
        excluded_bundles=len(excluded),
        variants=[s.row(s is best) for s in scores],
        chosen_variant=best.variant.name,
        threshold=best.threshold,
        veto_threshold=veto,
        strong_threshold=strong,
        methods=methods,
        recommended_method=recommended,
        final_packets=len(packets),
        final_pages=sum(p.page_count for p in packets),
        model_path=str(path),
        oof_path=str(oof_path(settings)),
    )
    result.ablation_path = str(write_ablation_report(settings, result))
    return result


def write_ablation_report(settings: Settings, result: TrainResult) -> Path:
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "folds": result.folds,
        "oof_packets": result.oof_packets,
        "excluded_bundles": result.excluded_bundles,
        "variants": result.variants,
        "chosen_variant": result.chosen_variant,
        "pairwise_threshold": result.threshold,
        "hybrid": {"veto_threshold": result.veto_threshold, "strong_threshold": result.strong_threshold},
        "validation": result.methods,
        "recommended_method": result.recommended_method,
    }
    path = settings.project_root / "reports" / ABLATION_NAME
    write_atomic(path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return path


def format_train_result(result: TrainResult) -> list[str]:
    lines = [
        (
            f"train-splitter: {result.folds} company folds, {result.oof_packets} packets scored out of fold, "
            f"{result.excluded_bundles} cross-fold bundles left out"
        ),
        "  feature variants (out of fold, each at its own tuned threshold; * = chosen):",
        f"    {'variant':<30}{'feats':>6}{'thr':>6}{'P':>8}{'R':>8}{'F1':>8}{'exact':>8}",
    ]
    for row in result.variants:
        mark = " *" if row["chosen"] else ""
        lines.append(
            f"    {row['variant']:<30}{row['features']:>6}{row['threshold']:>6.2f}{row['precision']:>8.3f}"
            f"{row['recall']:>8.3f}{row['f1']:>8.3f}{row['exact_match']:>8.3f}{mark}"
        )
    lines += [
        (
            f"  chosen variant {result.chosen_variant}: pairwise threshold {result.threshold:.2f}; "
            f"hybrid veto {result.veto_threshold:.2f}, strong {result.strong_threshold:.2f}"
        ),
        "  methods on the out-of-fold packets:",
        f"    {'method':<10}{'kind':<9}{'packets':>8}{'P':>8}{'R':>8}{'F1':>8}{'exact':>8}",
    ]
    for method in METHOD_ORDER:
        summary = result.methods[method]
        for kind, s in [("all", summary["overall"]), *summary["by_kind"].items()]:
            lines.append(
                f"    {method:<10}{kind:<9}{s['packets']:>8}{s['precision']:>8.3f}{s['recall']:>8.3f}"
                f"{s['f1']:>8.3f}{s['exact_match']:>8.3f}"
            )
    lines += [
        f"  recommended split.method (best out-of-fold F1): {result.recommended_method}",
        f"  final model: {result.final_packets} packets, {result.final_pages:,} pages -> {result.model_path}",
        f"  out-of-fold probabilities (for diagnose-split --oof): {result.oof_path}",
        f"  ablation report: {result.ablation_path}",
    ]
    return lines
