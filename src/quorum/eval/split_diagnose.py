"""Explain splitter errors on chosen packets, and measure the EDGAR wrapper-line artifact.

diagnose writes reports/split_error_analysis.md: per packet and method, the true and predicted starts and, for
every false start and missed start, the pairwise probability, the rules signals that fired, the footer number
and the first top lines. The EDGAR scan counts rendered pages carrying a filing-wrapper line such as
"EX-21 4 nke-20250531exhibit21.htm EX-21" (a dataset artifact a real mailroom PDF would not have) and
saves the counts to reports/edgar_header_artifact.json; the markdown report always includes the latest scan.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pymupdf

from quorum.config import Settings
from quorum.eval.split_data import EvalPacket, cached_features, load_split_packets
from quorum.eval.split_eval import available_splitters
from quorum.eval.train_splitter import method_starts, oof_path
from quorum.fileio import write_atomic
from quorum.pdfutils.pages import PageFeatures
from quorum.simulator.files import DatasetError, require_jsonl
from quorum.simulator.packets import SPLIT_TEST, SPLIT_TRAIN
from quorum.simulator.render import RENDER_FIELDS, RENDER_OPTIONAL, STATUS_OK, rendered_path
from quorum.split.base import Splitter
from quorum.split.hybrid import HybridSplitter
from quorum.split.llm import LlmSplitter
from quorum.split.pairwise import (
    PairwiseSplitter,
    SplitterModelError,
    load_bundle,
    model_path,
    rules_start_flags,
)
from quorum.split.rules import RulesSplitter, page_signals, recent_labels

REPORT_NAME = "split_error_analysis.md"
EDGAR_REPORT_NAME = "edgar_header_artifact.json"
METHODS = ("rules", "pairwise", "hybrid", "llm")
OOF_METHODS = ("rules", "pairwise", "hybrid")
DEFAULT_TOP = 5
TEST_WARNING = "TEST SET - use sparingly"
OOF_HEADER = (
    "OUT-OF-FOLD diagnosis (train companies; each packet scored by a model that never saw its companies)"
)
TOP_LINES_SHOWN = 3
EDGAR_LINE = re.compile(
    r"^(EX-\d+(\.\d+)?[A-Z]?|10-K|10-Q|8-K)(/A)?\s+\d+\s+\S+\.(htm|html|txt)\b", re.IGNORECASE
)

ProgressFn = Callable[[int, int], None]


@dataclass(frozen=True)
class PageError:
    error: str  # "false start" | "missed start"
    page: int  # 0-based
    probability: float | None  # pairwise probability that the page starts a document
    signals: tuple[str, ...]  # rules signals that fired
    footer: int | None
    top_lines: tuple[str, ...]
    footer_prefix: str | None = None

    @property
    def footer_text(self) -> str:
        if self.footer is None:
            return "-"
        return f"{self.footer_prefix}-{self.footer}" if self.footer_prefix else str(self.footer)


@dataclass
class PacketDiagnosis:
    packet_id: str
    kind: str
    page_count: int
    method: str
    true_starts: list[int]
    predicted: list[int]
    errors: list[PageError] = field(default_factory=list)

    @property
    def false_starts(self) -> int:
        return sum(1 for e in self.errors if e.error == "false start")

    @property
    def missed_starts(self) -> int:
        return sum(1 for e in self.errors if e.error == "missed start")


@dataclass
class DiagnoseResult:
    diagnoses: list[PacketDiagnosis]
    unknown: list[str]
    edgar: dict[str, Any] | None
    report_path: Path
    lines: list[str]


def diagnose_packet(
    packet: EvalPacket,
    pages: Sequence[PageFeatures],
    predicted: Sequence[int],
    method: str,
    probs: np.ndarray | None,
) -> PacketDiagnosis:
    """Compare predicted starts with the truth and describe every wrong page."""
    truth = set(packet.true_starts)
    labels = recent_labels(pages)
    errors = []
    for page in sorted((set(predicted) - truth) | (truth - set(predicted))):
        features = pages[page]
        signals = page_signals(features, pages[page - 1] if page else None, labels[page])
        errors.append(
            PageError(
                error="false start" if page not in truth else "missed start",
                page=page,
                probability=float(probs[page - 1]) if probs is not None and page >= 1 else None,
                signals=tuple(name for name, fired in signals.items() if fired),
                footer=features.footer_page_number,
                footer_prefix=features.footer_prefix,
                top_lines=tuple(features.top_lines[:TOP_LINES_SHOWN]),
            )
        )
    return PacketDiagnosis(
        packet.packet_id, packet.kind, packet.page_count, method, sorted(truth), list(predicted), errors
    )


def pick_splitters(settings: Settings, method: str | None) -> dict[str, Splitter]:
    """The requested method, else every available one (DatasetError: no usable model)."""
    if method is None:
        return available_splitters(settings)
    if method == "rules":
        return {"rules": RulesSplitter()}
    if method == "llm":
        return {"llm": LlmSplitter(settings)}
    try:
        bundle = load_bundle(model_path(settings))
    except (FileNotFoundError, SplitterModelError) as exc:
        raise DatasetError(f"diagnose-split --method {method}: {exc}") from exc
    if method == "hybrid":
        return {"hybrid": HybridSplitter.from_bundle(bundle)}
    return {"pairwise": PairwiseSplitter.from_bundle(bundle)}


def _pairwise_scorer(splitters: dict[str, Splitter], settings: Settings) -> PairwiseSplitter | None:
    for splitter in splitters.values():
        if isinstance(splitter, PairwiseSplitter):
            return splitter
        if isinstance(splitter, HybridSplitter):
            return splitter.pairwise
    try:
        return PairwiseSplitter.load(model_path(settings))
    except (FileNotFoundError, SplitterModelError):
        return None


def diagnose(
    settings: Settings,
    packet_ids: Sequence[str],
    method: str | None = None,
    edgar_scan: bool = False,
    progress: ProgressFn | None = None,
) -> DiagnoseResult:
    """Diagnose the packets (any split) with one or every method; optionally rescan the EDGAR artifact.
    Writes reports/split_error_analysis.md. Raises DatasetError (no manifest, no model for the method)."""
    packets = {p.packet_id: p for p in load_split_packets(settings, None)}
    unknown = [pid for pid in packet_ids if pid not in packets]
    splitters = pick_splitters(settings, method)
    scorer = _pairwise_scorer(splitters, settings)

    diagnoses = []
    for packet_id in packet_ids:
        packet = packets.get(packet_id)
        if packet is None:
            continue
        pages = cached_features(settings, packet)
        probs = scorer.boundary_scores(pages) if scorer is not None else None
        for name, splitter in splitters.items():
            diagnoses.append(diagnose_packet(packet, pages, splitter.predict_starts(pages), name, probs))

    splits = {packets[pid].split for pid in packet_ids if pid in packets}
    notes = []
    if SPLIT_TEST in splits:
        notes.append(
            f"**{TEST_WARNING}**: test packets are held out for the final evaluation; every look at them "
            "leaks into later choices. Prefer diagnose-split --oof."
        )
    if SPLIT_TRAIN in splits:
        notes.append(
            "Train packets here are in-sample: the saved model was trained on them. Use diagnose-split --oof "
            "for honest errors."
        )
    return _finish(settings, diagnoses, unknown, notes, scorer is not None, edgar_scan, progress)


def _finish(
    settings: Settings,
    diagnoses: list[PacketDiagnosis],
    unknown: list[str],
    notes: list[str],
    has_model: bool,
    edgar_scan: bool,
    progress: ProgressFn | None,
) -> DiagnoseResult:
    """Run or reload the EDGAR scan, then write reports/split_error_analysis.md."""
    reports_dir = settings.project_root / "reports"
    edgar_path = reports_dir / EDGAR_REPORT_NAME
    edgar: dict[str, Any] | None = None
    if edgar_scan:
        edgar = scan_edgar_headers(settings, progress)
        write_atomic(edgar_path, (json.dumps(edgar, indent=2) + "\n").encode("utf-8"))
    elif edgar_path.is_file():
        try:
            edgar = json.loads(edgar_path.read_text(encoding="utf-8"))
        except ValueError:
            edgar = None

    lines = format_report(diagnoses, unknown, edgar, has_model, notes)
    report_path = reports_dir / REPORT_NAME
    write_atomic(report_path, ("\n".join(lines) + "\n").encode("utf-8"))
    return DiagnoseResult(diagnoses, unknown, edgar, report_path, lines)


def load_oof(settings: Settings) -> dict[str, Any]:
    """The OOF sidecar saved by train-splitter, checked against the saved model. Raises DatasetError."""
    try:
        bundle = load_bundle(model_path(settings))
    except (FileNotFoundError, SplitterModelError) as exc:
        raise DatasetError(f"diagnose-split --oof: {exc}") from exc
    path = oof_path(settings)
    if not path.is_file():
        raise DatasetError(
            f"diagnose-split --oof: {path} not found; run: python -m quorum.cli train-splitter"
        )
    try:
        sidecar = joblib.load(path)
    except Exception as exc:  # any unpickling problem means the file is unusable
        raise DatasetError(f"diagnose-split --oof: cannot read {path}: {exc}") from exc
    if not isinstance(sidecar, dict) or sidecar.get("trained_at") != bundle["trained_at"]:
        raise DatasetError(
            f"diagnose-split --oof: {path} does not belong to the saved model; run: python -m quorum.cli "
            "train-splitter"
        )
    return sidecar


def diagnose_oof(
    settings: Settings,
    top: int = DEFAULT_TOP,
    method: str | None = None,
    edgar_scan: bool = False,
    progress: ProgressFn | None = None,
) -> DiagnoseResult:
    """Diagnose the train packets with the most out-of-fold errors, per method (rules, pairwise, hybrid),
    using the OOF probabilities saved by train-splitter: each packet is scored by a model that never saw its
    companies. Raises DatasetError (no model or sidecar, they disagree, --method llm)."""
    if method is not None and method not in OOF_METHODS:
        raise DatasetError(f"diagnose-split --oof supports {', '.join(OOF_METHODS)}, not {method}")
    sidecar = load_oof(settings)
    probs: dict[str, np.ndarray] = sidecar["probs"]
    packets = {p.packet_id: p for p in load_split_packets(settings, SPLIT_TRAIN)}
    missing = sorted(set(probs) - set(packets))
    if missing:
        raise DatasetError(
            f"diagnose-split --oof: {len(missing)} packets of the saved OOF scores are not train packets in "
            "the manifest (dataset rebuilt?); run: python -m quorum.cli train-splitter"
        )
    methods = [method] if method else list(OOF_METHODS)

    scored: list[tuple[str, int, str, PacketDiagnosis]] = []
    for packet_id in sorted(probs):
        packet = packets[packet_id]
        pages = cached_features(settings, packet)
        packet_probs = np.asarray(probs[packet_id])
        if len(packet_probs) != max(len(pages) - 1, 0):
            raise DatasetError(
                f"diagnose-split --oof: {packet_id} changed since training; rerun train-splitter"
            )
        starts = method_starts(
            np.asarray(rules_start_flags(pages)[1:], dtype=bool),
            packet_probs,
            len(pages),
            sidecar["threshold"],
            sidecar["veto_threshold"],
            sidecar["strong_threshold"],
        )
        for name in methods:
            diagnosis = diagnose_packet(packet, pages, starts[name], name, packet_probs)
            scored.append((name, len(diagnosis.errors), packet_id, diagnosis))

    diagnoses = []
    for name in methods:
        ranked = sorted((s for s in scored if s[0] == name and s[1] > 0), key=lambda s: (-s[1], s[2]))
        diagnoses += [s[3] for s in ranked[:top]]
    notes = [
        (
            f"{OOF_HEADER}. Worst {top} packets per method by boundary errors; variant "
            f"{sidecar['variant']['name']}, pairwise threshold {sidecar['threshold']:.2f}, hybrid veto "
            f"{sidecar['veto_threshold']:.2f} / strong {sidecar['strong_threshold']:.2f}."
        )
    ]
    return _finish(settings, diagnoses, [], notes, True, edgar_scan, progress)


# --------------------------------------------------------------------------- EDGAR artifact


def _counter() -> dict[str, int]:
    return {"documents": 0, "documents_first_page": 0, "pages": 0, "pages_with_line": 0}


def has_edgar_line(text: str) -> bool:
    return any(EDGAR_LINE.match(line.strip()) for line in text.splitlines())


def scan_edgar_headers(settings: Settings, progress: ProgressFn | None = None) -> dict[str, Any]:
    """Count rendered documents (rendered.jsonl, status ok) and pages carrying an EDGAR wrapper line,
    by doc_type and by ticker. Unreadable PDFs are listed under errors."""
    rows = [
        r
        for r in require_jsonl(rendered_path(settings), RENDER_FIELDS, "render", RENDER_OPTIONAL)
        if r["status"] == STATUS_OK
    ]
    totals = _counter()
    by_type: dict[str, dict[str, int]] = defaultdict(_counter)
    by_ticker: dict[str, dict[str, int]] = defaultdict(_counter)
    errors: list[str] = []
    for done, row in enumerate(rows, start=1):
        try:
            with pymupdf.open(settings.paths.pdf_dir / row["pdf_path"]) as doc:
                flags = [has_edgar_line(page.get_text("text")) for page in doc]
        except Exception as exc:  # noqa: BLE001 - one unreadable PDF must not stop the scan
            errors.append(f"{row['pdf_path']}: {type(exc).__name__}: {exc}")
            continue
        for counter in (totals, by_type[row["doc_type"]], by_ticker[row["ticker"]]):
            counter["documents"] += 1
            counter["documents_first_page"] += int(bool(flags and flags[0]))
            counter["pages"] += len(flags)
            counter["pages_with_line"] += sum(flags)
        if progress and (done % 100 == 0 or done == len(rows)):
            progress(done, len(rows))
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pattern": EDGAR_LINE.pattern,
        "totals": totals,
        "by_doc_type": [{"doc_type": key, **by_type[key]} for key in sorted(by_type)],
        "by_ticker": [{"ticker": key, **by_ticker[key]} for key in sorted(by_ticker)],
        "errors": errors,
    }


# --------------------------------------------------------------------------- report


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _pages(starts: Sequence[int]) -> str:
    return ", ".join(str(s + 1) for s in starts) or "-"


def format_report(
    diagnoses: Sequence[PacketDiagnosis],
    unknown: Sequence[str],
    edgar: dict[str, Any] | None,
    has_model: bool,
    notes: Sequence[str] = (),
) -> list[str]:
    """Markdown lines (also logged to the console). Pages are 1-based, 0-based index in brackets."""
    lines = [
        "# Split error analysis",
        "",
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')}. Pages are 1-based; the 0-based index "
        "is in brackets. p = pairwise probability that the page starts a document"
        + ("." if has_model else " (no model: n/a)."),
    ]
    for note in notes:
        lines += ["", note]
    if unknown:
        lines += ["", f"Unknown packet ids: {', '.join(unknown)}"]
    current = None
    for diagnosis in diagnoses:
        if diagnosis.packet_id != current:
            current = diagnosis.packet_id
            lines += ["", f"## {diagnosis.packet_id} ({diagnosis.kind}, {diagnosis.page_count} pages)"]
        lines += [
            "",
            (
                f"### {diagnosis.method}: {diagnosis.false_starts} false starts, "
                f"{diagnosis.missed_starts} missed starts"
            ),
            "",
            f"- true starts: {_pages(diagnosis.true_starts)}",
            f"- predicted:   {_pages(diagnosis.predicted)}",
        ]
        if diagnosis.errors:
            lines += [
                "",
                "| error | page | p | rules signals | footer | top lines |",
                "|---|---|---|---|---|---|",
            ]
        for e in diagnosis.errors:
            p = f"{e.probability:.2f}" if e.probability is not None else "n/a"
            lines.append(
                f"| {e.error} | {e.page + 1} [{e.page}] | {p} | {', '.join(e.signals) or '-'} | "
                f"{e.footer_text} | {_cell(' / '.join(e.top_lines)) or '-'} |"
            )
    lines += ["", "## EDGAR wrapper lines (known dataset artifact)", ""]
    if edgar is None:
        lines.append("Not scanned yet; run: python -m quorum.cli diagnose-split --packet ID --edgar-scan")
        return lines
    t = edgar["totals"]
    lines += [
        f"Scanned {edgar['generated_at']}; pattern `{edgar['pattern']}`.",
        "",
        (
            f"{t['documents_first_page']} of {t['documents']} rendered documents have the line on their "
            f"first page; {t['pages_with_line']} of {t['pages']} pages carry it."
        ),
    ]
    for title, key, rows in (
        ("By doc type", "doc_type", edgar["by_doc_type"]),
        ("By company", "ticker", edgar["by_ticker"]),
    ):
        lines += [
            "",
            f"### {title}",
            "",
            f"| {key} | documents | first page has it | pages | pages with it |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r[key]} | {r['documents']} | {r['documents_first_page']} | {r['pages']} "
            f"| {r['pages_with_line']} |"
            for r in rows
        ]
    if edgar.get("errors"):
        lines += ["", f"Unreadable PDFs: {len(edgar['errors'])}"]
    return lines
