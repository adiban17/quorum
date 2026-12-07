"""Evaluate every available splitter on the test packets and write reports/split_eval.json."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quorum.config import Settings
from quorum.eval.metrics import BoundaryCounts, boundary_counts, exact_matches, prf
from quorum.eval.split_data import ProgressFn, cached_features, load_split_packets
from quorum.fileio import write_atomic
from quorum.llm.provider import get_provider
from quorum.pdfutils.pages import PageFeatures
from quorum.simulator.packets import SPLIT_TEST
from quorum.split.base import Splitter, starts_to_ranges
from quorum.split.hybrid import HybridSplitter
from quorum.split.llm import LlmSplitter
from quorum.split.pairwise import PairwiseSplitter, SplitterModelError, load_bundle, model_path
from quorum.split.rules import RulesSplitter

logger = logging.getLogger(__name__)

REPORT_NAME = "split_eval.json"
WORST_COUNT = 5
PROGRESS_EVERY = 10


@dataclass
class Tally:
    """Running totals for one method (overall or one packet kind)."""

    packets: int = 0
    counts: BoundaryCounts = field(default_factory=BoundaryCounts)
    true_docs: int = 0
    exact: int = 0
    seconds: float = 0.0

    def add(self, counts: BoundaryCounts, true_docs: int, exact: int, seconds: float) -> None:
        self.packets += 1
        self.counts.add(counts)
        self.true_docs += true_docs
        self.exact += exact
        self.seconds += seconds

    def summary(self) -> dict[str, Any]:
        precision, recall, f1 = prf(self.counts)
        return {
            "packets": self.packets,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "exact_match": round(self.exact / self.true_docs, 4) if self.true_docs else 0.0,
            "seconds_per_packet": round(self.seconds / self.packets, 4) if self.packets else 0.0,
        }


@dataclass
class SplitEvalResult:
    report: dict[str, Any]
    report_path: Path
    errors: list[str] = field(default_factory=list)


def available_splitters(settings: Settings) -> dict[str, Splitter]:
    """rules always; pairwise and hybrid if the model loads; llm if a provider is configured."""
    splitters: dict[str, Splitter] = {"rules": RulesSplitter()}
    try:
        bundle = load_bundle(model_path(settings))
        splitters["pairwise"] = PairwiseSplitter.from_bundle(bundle)
        splitters["hybrid"] = HybridSplitter.from_bundle(bundle)
    except FileNotFoundError:
        logger.info("eval-split: no model at %s; skipping pairwise and hybrid", model_path(settings))
    except SplitterModelError as exc:
        logger.warning("eval-split: skipping pairwise and hybrid: %s", exc)
    provider = get_provider(settings)
    if provider is not None:
        splitters["llm"] = LlmSplitter(settings, provider)
    return splitters


def evaluate_packets(
    splitters: dict[str, Splitter],
    packets: list[tuple[str, str, list[tuple[int, int]], list[PageFeatures]]],
) -> dict[str, Any]:
    """Score each splitter on (packet_id, kind, true 0-based ranges, page features) tuples."""
    methods: dict[str, Any] = {}
    for name, splitter in splitters.items():
        overall = Tally()
        by_kind: dict[str, Tally] = defaultdict(Tally)
        per_packet = []
        for packet_id, kind, true_ranges, pages in packets:
            began = time.perf_counter()
            starts = splitter.predict_starts(pages)
            seconds = time.perf_counter() - began
            counts = boundary_counts([s for s, _e in true_ranges], starts)
            exact = exact_matches(true_ranges, starts_to_ranges(starts, len(pages)))
            overall.add(counts, len(true_ranges), exact, seconds)
            by_kind[kind].add(counts, len(true_ranges), exact, seconds)
            per_packet.append(
                {
                    "packet_id": packet_id,
                    "kind": kind,
                    "errors": counts.errors,
                    "false_starts": counts.fp,
                    "missed_starts": counts.fn,
                    "true_docs": len(true_ranges),
                    "predicted_docs": len(starts),
                }
            )
        worst = sorted(per_packet, key=lambda r: (-r["errors"], r["packet_id"]))[:WORST_COUNT]
        methods[name] = {
            "overall": overall.summary(),
            "by_kind": {kind: by_kind[kind].summary() for kind in sorted(by_kind)},
            "worst": [r for r in worst if r["errors"] > 0],
        }
    return methods


def evaluate_split(settings: Settings, progress: ProgressFn | None = None) -> SplitEvalResult:
    """Run every available splitter on the test packets; write project_root/reports/split_eval.json."""
    test_packets = load_split_packets(settings, SPLIT_TEST)
    errors: list[str] = []
    inputs = []
    for done, packet in enumerate(test_packets, start=1):
        try:
            pages = cached_features(settings, packet)
            if len(pages) != packet.page_count:
                raise ValueError(f"PDF has {len(pages)} pages, manifest says {packet.page_count}")
            inputs.append((packet.packet_id, packet.kind, list(packet.true_ranges), pages))
        except Exception as exc:  # noqa: BLE001 - one unreadable packet must not stop the evaluation
            errors.append(f"{packet.packet_id}: {type(exc).__name__}: {exc}")
            logger.warning("eval-split: %s skipped: %s", packet.packet_id, exc)
        if progress and (done % PROGRESS_EVERY == 0 or done == len(test_packets)):
            progress(done, len(test_packets))

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": SPLIT_TEST,
        "packets": len(inputs),
        "packet_errors": len(errors),
        "methods": evaluate_packets(available_splitters(settings), inputs),
    }
    path = settings.project_root / "reports" / REPORT_NAME
    write_atomic(path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return SplitEvalResult(report=report, report_path=path, errors=errors)


def format_split_eval(result: SplitEvalResult) -> list[str]:
    report = result.report
    lines = [
        (
            f"eval-split: {report['packets']} test packets, {report['packet_errors']} unreadable, "
            f"report {result.report_path}"
        ),
        f"  {'method':<10}{'kind':<9}{'packets':>8}{'P':>8}{'R':>8}{'F1':>8}{'exact':>8}{'s/pkt':>9}",
    ]
    for name, data in report["methods"].items():
        rows = [("all", data["overall"])] + list(data["by_kind"].items())
        for kind, s in rows:
            lines.append(
                f"  {name:<10}{kind:<9}{s['packets']:>8}{s['precision']:>8.3f}{s['recall']:>8.3f}"
                f"{s['f1']:>8.3f}{s['exact_match']:>8.3f}{s['seconds_per_packet']:>9.4f}"
            )
    for name, data in report["methods"].items():
        worst = ", ".join(f"{w['packet_id']} ({w['kind']}, {w['errors']} errors)" for w in data["worst"])
        lines.append(f"  worst {name}: {worst or 'none'}")
    lines += [f"  error: {e}" for e in result.errors]
    return lines
