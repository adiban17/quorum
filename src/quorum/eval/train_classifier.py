"""Train the document-type classifier on true documents cut from the train packets.

Ground-truth boundaries and SEC types come from the manifest (through quorum.eval.split_data), which is why
this lives in quorum.eval. C is chosen on out-of-fold (OOF) predictions over company folds (the splitter's
sector-stratified company folds): every document belongs to one company, so each is scored by a model that
never saw its company. The chosen C is then refit on every train document and saved.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from quorum.classify.doc_classifier import (
    CLASSES,
    build_features,
    build_model,
    build_pipeline,
    document_text,
    model_path,
    normalise_type,
    save_bundle,
)
from quorum.config import Settings
from quorum.eval.metrics import classification_summary
from quorum.eval.split_data import PROGRESS_EVERY, EvalPacket, ProgressFn, cached_features, load_split_packets
from quorum.eval.train_splitter import company_folds, company_sectors
from quorum.fileio import write_atomic
from quorum.simulator.files import DatasetError
from quorum.simulator.packets import SPLIT_TRAIN

logger = logging.getLogger(__name__)

C_GRID: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CV_REPORT_NAME = "classify_cv.json"

LogFn = Callable[[str], None]


@dataclass(frozen=True)
class TrueDoc:
    packet_id: str
    ticker: str
    raw_type: str
    accession: str
    label: str
    text: str


@dataclass
class DocSet:
    docs: list[TrueDoc] = field(default_factory=list)
    duplicates: int = 0  # documents seen before in another packet (same accession and SEC type)
    errors: list[tuple[str, str]] = field(default_factory=list)  # (packet_id, message) of unreadable packets


def packet_documents(packet: EvalPacket, page_texts: Sequence[str]) -> list[TrueDoc]:
    """The packet's true documents with their classifier text and normalised label."""
    if len(page_texts) != packet.page_count:
        raise DatasetError(
            f"{packet.packet_id}: PDF has {len(page_texts)} pages, the manifest says {packet.page_count}"
        )
    return [
        TrueDoc(
            packet.packet_id,
            meta.ticker,
            meta.raw_type,
            meta.accession,
            normalise_type(meta.raw_type),
            document_text(page_texts[start : end + 1]),
        )
        for (start, end), meta in zip(packet.true_ranges, packet.docs, strict=True)
    ]


def true_documents(
    settings: Settings, split: str, progress: ProgressFn | None = None, keep_going: bool = False
) -> DocSet:
    """True documents of one split, deduplicated by (accession, SEC type), first packet (by packet_id) wins.
    Page text comes from the per-packet feature cache (keyed by the PDF's sha256). An unreadable packet raises,
    or with keep_going is recorded in errors and skipped."""
    packets = load_split_packets(settings, split)
    result = DocSet()
    seen: set[tuple[str, str]] = set()
    for done, packet in enumerate(packets, start=1):
        try:
            texts = [page.text for page in cached_features(settings, packet)]
            docs = packet_documents(packet, texts)
        except Exception as exc:
            if not keep_going:
                raise
            message = f"{type(exc).__name__}: {exc}"
            logger.warning("classifier data: packet %s skipped: %s", packet.packet_id, message)
            result.errors.append((packet.packet_id, message))
            docs = []
        for doc in docs:
            key = (doc.accession, doc.raw_type)
            if key in seen:
                result.duplicates += 1
                continue
            seen.add(key)
            result.docs.append(doc)
        if progress and (done % PROGRESS_EVERY == 0 or done == len(packets)):
            progress(done, len(packets))
    return result


# --------------------------------------------------------------------------- cross-validation


@dataclass
class OofPredictions:
    labels: list[str]
    confidence: list[float]


def cross_validate(
    docs: Sequence[TrueDoc], folds: dict[str, int], c_grid: Sequence[float] = C_GRID
) -> dict[float, OofPredictions]:
    """OOF predictions for every C. Per fold the features are fitted on that fold's training documents only,
    then one logistic regression per C."""
    n = len(docs)
    texts = [d.text for d in docs]
    y = np.asarray([d.label for d in docs])
    oof = {c: OofPredictions([""] * n, [0.0] * n) for c in c_grid}
    for fold in range(max(folds.values()) + 1):
        held = [i for i, d in enumerate(docs) if folds[d.ticker] == fold]
        fit = [i for i, d in enumerate(docs) if folds[d.ticker] != fold]
        if not held:
            continue
        if len(set(y[fit].tolist())) < 2:
            raise DatasetError(
                f"train-classifier: fold {fold}'s training documents have fewer than 2 classes"
            )
        features = build_features()
        x_fit = features.fit_transform([texts[i] for i in fit])
        x_held = features.transform([texts[i] for i in held])
        for c in c_grid:
            model = build_model(c).fit(x_fit, y[fit])
            probs = model.predict_proba(x_held)
            best = probs.argmax(axis=1)
            for row, i in enumerate(held):
                oof[c].labels[i] = str(model.classes_[best[row]])
                oof[c].confidence[i] = float(probs[row, best[row]])
    return oof


def choose_c(truth: Sequence[str], oof: dict[float, OofPredictions]) -> tuple[float, list[dict[str, Any]]]:
    """The C with the best OOF macro-F1 (ties: the smaller C), and one row per C."""
    rows = []
    for c, predictions in sorted(oof.items()):
        summary = classification_summary(truth, predictions.labels, CLASSES)
        rows.append({"c": c, "accuracy": summary["accuracy"], "macro_f1": summary["macro_f1"]})
    best = max(rows, key=lambda r: (r["macro_f1"], -r["c"]))
    for row in rows:
        row["chosen"] = row is best
    return float(best["c"]), rows


# --------------------------------------------------------------------------- entry point


@dataclass
class ClassifierTrainResult:
    documents: int = 0
    duplicates: int = 0
    companies: int = 0
    folds: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    c_rows: list[dict[str, Any]] = field(default_factory=list)
    chosen_c: float = 1.0
    oof: dict[str, Any] = field(default_factory=dict)
    model_path: str = ""
    report_path: str = ""


def train_classifier(
    settings: Settings, progress: ProgressFn | None = None, log: LogFn | None = None
) -> ClassifierTrainResult:
    """Choose C on company-fold OOF predictions, refit on all train documents, save the model and
    reports/classify_cv.json. Raises DatasetError."""
    log = log or logger.info
    data = true_documents(settings, SPLIT_TRAIN, progress)
    docs = data.docs
    if not docs:
        raise DatasetError("train-classifier: the manifest has no train documents")
    truth = [d.label for d in docs]
    if len(set(truth)) < 2:
        raise DatasetError("train-classifier needs at least 2 document classes in the train documents")
    tickers = sorted({d.ticker for d in docs})
    if len(tickers) < 2:
        raise DatasetError(f"train-classifier needs at least 2 train companies, found {len(tickers)}")
    seed = settings.dataset.seed
    folds = company_folds(tickers, company_sectors(settings), settings.classify.cv_folds, seed)
    k = max(folds.values()) + 1
    log(
        f"train-classifier: {len(docs)} train documents ({data.duplicates} duplicates dropped), "
        f"{len(tickers)} companies in {k} folds; C grid {', '.join(f'{c:g}' for c in C_GRID)}"
    )

    oof = cross_validate(docs, folds)
    chosen_c, c_rows = choose_c(truth, oof)
    best = oof[chosen_c]
    summary = classification_summary(
        truth, best.labels, CLASSES, best.confidence, settings.classify.review_confidence
    )
    log(f"train-classifier: chose C={chosen_c:g}; refitting on all {len(docs)} train documents")

    pipeline = build_pipeline(chosen_c).fit([d.text for d in docs], truth)
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    validation = {"c": chosen_c, "accuracy": summary["accuracy"], "macro_f1": summary["macro_f1"]}
    path = model_path(settings)
    save_bundle(path, pipeline, chosen_c, trained_at, validation)

    result = ClassifierTrainResult(
        documents=len(docs),
        duplicates=data.duplicates,
        companies=len(tickers),
        folds=k,
        class_counts=dict(sorted(Counter(truth).items())),
        c_rows=c_rows,
        chosen_c=chosen_c,
        oof=summary,
        model_path=str(path),
    )
    result.report_path = str(write_cv_report(settings, result, trained_at))
    return result


def write_cv_report(settings: Settings, result: ClassifierTrainResult, trained_at: str) -> Path:
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "trained_at": trained_at,
        "documents": result.documents,
        "duplicates_dropped": result.duplicates,
        "companies": result.companies,
        "folds": result.folds,
        "class_counts": result.class_counts,
        "c_grid": result.c_rows,
        "chosen_c": result.chosen_c,
        "oof": result.oof,
    }
    path = settings.project_root / "reports" / CV_REPORT_NAME
    write_atomic(path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return path


def format_summary_lines(summary: dict[str, Any], title: str) -> list[str]:
    """Accuracy, macro-F1, per-class table, top confusions and the review split, for the CLI."""
    lines = [
        (
            f"  {title}: {summary['documents']} documents, accuracy {summary['accuracy']:.3f}, "
            f"macro-F1 {summary['macro_f1']:.3f}"
        ),
        f"    {'class':<8}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}",
    ]
    for row in summary.get("per_class", []):
        lines.append(
            f"    {row['class']:<8}{row['precision']:>8.3f}{row['recall']:>8.3f}{row['f1']:>8.3f}"
            f"{row['support']:>9}"
        )
    confusions = summary.get("top_confusions", [])
    lines.append(
        "  most confused (true -> predicted): "
        + (", ".join(f"{c['true']} -> {c['predicted']} ({c['count']})" for c in confusions) or "none")
    )
    review = summary.get("review")
    if review:
        lines.append(
            f"  below confidence {review['threshold']}: {review['below']} documents "
            f"({review['below_share']:.1%}); accuracy confident {review['accuracy_confident']}, "
            f"below {review['accuracy_below']}"
        )
    return lines


def format_train_result(result: ClassifierTrainResult) -> list[str]:
    lines = [
        (
            f"train-classifier: {result.documents} documents ({result.duplicates} duplicates dropped), "
            f"{result.companies} companies, {result.folds} company folds"
        ),
        "  classes: " + ", ".join(f"{k} {v}" for k, v in result.class_counts.items()),
        "  C (out of fold; * = chosen):",
    ]
    for row in result.c_rows:
        mark = " *" if row["chosen"] else ""
        lines.append(
            f"    C={row['c']:<6g} accuracy {row['accuracy']:.3f}  macro-F1 {row['macro_f1']:.3f}{mark}"
        )
    lines += format_summary_lines(result.oof, f"out of fold at C={result.chosen_c:g}")
    lines += [f"  model: {result.model_path}", f"  report: {result.report_path}"]
    return lines
