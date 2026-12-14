"""Statement-page finder accuracy on the hand-labelled test-split 10-Ks.

Labels: data/labels/statement_pages.csv with columns ticker, accession, statement, pages (other columns, such as
the template's pdf_path, are ignored). pages are 1-based within the 10-K main document ("45", "45;46" or "45-46";
"none" = the statement is not in the document; empty = not labelled yet, reported but not scored). Labels exist
only for the test split. Before a document is scored, its manifest page range must have as many pages as the rendered
10-K PDF the labels were read from; otherwise the labels would be on a different page basis.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from quorum.classify.page_classifier import find_statement_pages
from quorum.config import Settings
from quorum.db.status import Statement
from quorum.eval.dataset_stats import load_manifest
from quorum.eval.tenk_docs import (
    RenderedMain,
    TenkDoc,
    labels_path,
    list_tenks,
    rendered_main_pdfs,
    rendered_pdf_for,
    reports_dir,
    template_path,
    tenk_documents,
    write_report,
)
from quorum.fileio import write_atomic
from quorum.simulator.files import DatasetError
from quorum.simulator.packets import SPLIT_TEST

logger = logging.getLogger(__name__)

REPORT_NAME = "statement_pages_eval.json"
LABEL_COLUMNS = ("ticker", "accession", "statement", "pages")
TEMPLATE_COLUMNS = (*LABEL_COLUMNS, "pdf_path")
NOT_PRESENT = frozenset({"none", "n/a", "-"})  # pages value: the statement is not in this document
STATEMENT_NAMES: dict[str, Statement] = {
    "income": Statement.INCOME,
    "income_statement": Statement.INCOME,
    "balance": Statement.BALANCE,
    "balance_sheet": Statement.BALANCE,
    "cash_flow": Statement.CASH_FLOW,
    "cash_flows": Statement.CASH_FLOW,
    "cashflow": Statement.CASH_FLOW,
}

Labels = dict[tuple[str, Statement], list[int]]


@dataclass
class LabelFile:
    labels: Labels  # (accession, statement) -> pages; [] = the statement is not in the document
    tickers: dict[str, str]  # accession -> ticker, for every row read
    errors: list[dict[str, str]] = field(default_factory=list)  # unreadable or duplicate lines
    unlabelled: list[dict[str, str]] = field(default_factory=list)  # rows whose pages are still empty


@dataclass
class StatementPagesEval:
    report: dict[str, Any]
    path: Path
    errors: list[dict[str, str]] = field(default_factory=list)


def parse_statement(text: str) -> Statement:
    key = re.sub(r"[\s-]+", "_", text.strip().lower())
    if key in STATEMENT_NAMES:
        return STATEMENT_NAMES[key]
    return Statement(text.strip().upper())  # INCOME / BALANCE / CASH_FLOW; raises ValueError otherwise


def parse_pages(text: str) -> list[int]:
    """"45" -> [45]; "45;46", "45, 46" or "45 46" -> [45, 46]; "45-47" -> [45, 46, 47]; "none" or "" -> []."""
    if text.strip().lower() in NOT_PRESENT:
        return []
    pages: list[int] = []
    for part in re.split(r"[;,\s]+", text.strip()):
        if not part:
            continue
        if "-" in part:
            low, high = (int(v) for v in part.split("-", 1))
            if high < low:
                raise ValueError(f"page range {part!r} runs backwards")
            pages.extend(range(low, high + 1))
        else:
            pages.append(int(part))
    if any(page < 1 for page in pages):
        raise ValueError(f"pages {text!r} must be 1 or more")
    return sorted(set(pages))


def load_labels(path: Path) -> LabelFile:
    """The labels file: scored labels, tickers, errors for unreadable lines and rows not labelled yet (empty
    pages). Raises DatasetError when the file or a required column is missing."""
    if not path.is_file():
        raise DatasetError(f"{path} not found; hand-label the test 10-Ks first ({', '.join(LABEL_COLUMNS)})")
    result = LabelFile(labels={}, tickers={})
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in LABEL_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise DatasetError(f"{path} is missing columns: {', '.join(missing)}")
        for line_no, row in enumerate(reader, start=2):
            ticker = (row["ticker"] or "").strip()
            accession = (row["accession"] or "").strip()
            result.tickers.setdefault(accession, ticker)
            try:
                statement = parse_statement(row["statement"] or "")
                if not (row["pages"] or "").strip():
                    result.unlabelled.append({"ticker": ticker, "accession": accession, "statement": statement.value})
                    continue
                pages = parse_pages(row["pages"] or "")
            except ValueError as exc:
                result.errors.append({"ticker": ticker, "accession": accession, "error": f"line {line_no}: {exc}"})
                continue
            if (accession, statement) in result.labels:
                result.errors.append({"ticker": ticker, "accession": accession, "error": f"line {line_no}: duplicate label"})
                continue
            result.labels[(accession, statement)] = pages
    return result


def page_basis_error(doc: TenkDoc, rendered: dict[str, list[RenderedMain]]) -> str | None:
    """Why the labels' page basis cannot be trusted for this document, or None when the page counts agree."""
    path = rendered_pdf_for(doc, rendered)
    if path is None:
        return "no rendered main document in rendered.jsonl"
    if not path.is_file():
        return f"rendered PDF {path.name} is missing"
    try:
        with pymupdf.open(path) as pdf:
            pages = pdf.page_count
    except (RuntimeError, ValueError) as exc:
        return f"rendered PDF {path.name} cannot be opened: {exc}"
    if pages != doc.page_count:
        return f"manifest range has {doc.page_count} pages but the rendered 10-K PDF has {pages}"
    return None


def _ratio(correct: int, total: int) -> float | None:
    return round(correct / total, 4) if total else None


def evaluate_statement_pages(
    settings: Settings, progress: Callable[[int, int], None] | None = None
) -> StatementPagesEval:
    """Score find_statement_pages against the labels for every labelled test-split 10-K and write
    reports/statement_pages_eval.json. Raises DatasetError without a manifest or a labels file."""
    docs = tenk_documents(load_manifest(settings), SPLIT_TEST)
    label_file = load_labels(labels_path(settings))
    labels, label_tickers, errors = label_file.labels, label_file.tickers, label_file.errors
    by_accession = {doc.accession: doc for doc in docs}
    known = {a for a, _ in labels} | {row["accession"] for row in label_file.unlabelled}
    for accession in sorted(known - by_accession.keys()):
        errors.append(
            {"ticker": label_tickers.get(accession, ""), "accession": accession, "error": "not a test-split 10-K"}
        )
    labelled = [doc for doc in docs if any((doc.accession, s) in labels for s in Statement)]
    rendered = rendered_main_pdfs(settings)

    counts = {s: {"labelled": 0, "found": 0, "first_page_correct": 0, "exact_correct": 0} for s in Statement}
    rows: list[dict[str, Any]] = []
    evaluated = 0
    for index, doc in enumerate(labelled, start=1):
        problem = page_basis_error(doc, rendered)
        if problem is not None:
            errors.append({"ticker": doc.ticker, "accession": doc.accession, "error": problem})
        else:
            try:
                with pymupdf.open(settings.paths.packets_dir / doc.file) as pdf:
                    hits = find_statement_pages(
                        pdf, doc.start_page, doc.end_page, f"{doc.packet_id} {doc.ticker} {doc.accession}"
                    )
            except (RuntimeError, ValueError) as exc:
                errors.append({"ticker": doc.ticker, "accession": doc.accession, "error": f"cannot read packet: {exc}"})
            else:
                evaluated += 1
                for statement in Statement:
                    if (doc.accession, statement) not in labels:
                        continue
                    truth = labels[(doc.accession, statement)]
                    hit = hits.get(statement)
                    predicted = [doc.to_document(p) for p in hit.pages] if hit else []
                    first_ok = (predicted[0] == truth[0]) if predicted and truth else (not predicted and not truth)
                    exact_ok = sorted(predicted) == truth
                    tally = counts[statement]
                    tally["labelled"] += 1
                    tally["found"] += bool(predicted)
                    tally["first_page_correct"] += first_ok
                    tally["exact_correct"] += exact_ok
                    rows.append(
                        {
                            "ticker": doc.ticker,
                            "accession": doc.accession,
                            "packet_id": doc.packet_id,
                            "statement": statement.value,
                            "labelled": ";".join(map(str, truth)),
                            "predicted": ";".join(map(str, predicted)),
                            "score": hit.score if hit else None,
                            "first_page_ok": first_ok,
                            "exact_ok": exact_ok,
                        }
                    )
        if progress is not None:
            progress(index, len(labelled))

    report: dict[str, Any] = {
        "split": SPLIT_TEST,
        "test_10ks": len(docs),
        "labelled_documents": len(labelled),
        "evaluated_documents": evaluated,
        "unlabelled": [doc.accession for doc in docs if doc not in labelled],
        "unlabelled_rows": label_file.unlabelled,
        "statements": {
            s.value: {
                **tally,
                "first_page_accuracy": _ratio(tally["first_page_correct"], tally["labelled"]),
                "exact_accuracy": _ratio(tally["exact_correct"], tally["labelled"]),
            }
            for s, tally in counts.items()
        },
        "rows": rows,
        "errors": errors,
    }
    path = reports_dir(settings) / REPORT_NAME
    write_report(path, report)
    return StatementPagesEval(report=report, path=path, errors=errors)


def format_statement_pages_eval(result: StatementPagesEval) -> list[str]:
    report = result.report
    lines = [
        (
            f"eval-statement-pages: {report['evaluated_documents']}/{report['labelled_documents']} labelled test "
            f"10-Ks scored ({report['test_10ks']} in the test split)"
        ),
        f"  {'statement':<10}{'labelled':>9}{'found':>7}{'first page':>12}{'exact':>8}",
    ]
    for name, tally in report["statements"].items():
        first = tally["first_page_accuracy"]
        exact = tally["exact_accuracy"]
        lines.append(
            f"  {name:<10}{tally['labelled']:>9}{tally['found']:>7}"
            f"{'-' if first is None else f'{first:.1%}':>12}{'-' if exact is None else f'{exact:.1%}':>8}"
        )
    if report["unlabelled_rows"]:
        lines.append(f"  {len(report['unlabelled_rows'])} label rows still have empty pages (not scored)")
    for error in result.errors:
        lines.append(f"  error {error['ticker']} {error['accession']}: {error['error']}")
    lines.append(f"  report: {result.path}")
    return lines


def write_label_template(settings: Settings, force: bool = False) -> tuple[Path, int]:
    """Write data/labels/statement_pages_template.csv: three rows (INCOME, BALANCE, CASH_FLOW) per test-split 10-K
    with pages empty and the absolute path of the rendered 10-K PDF to label from. Returns (path, row count).
    Never writes statement_pages.csv; raises FileExistsError when the template exists and force is False."""
    path = template_path(settings)
    if path.resolve() == labels_path(settings).resolve():
        raise ValueError(f"refusing to overwrite the labels file {path}")
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; use --force to overwrite it")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(TEMPLATE_COLUMNS)
    rows = 0
    for listing in list_tenks(settings, SPLIT_TEST):
        for statement in Statement:
            pdf = str(listing.pdf_path) if listing.pdf_path is not None else ""
            writer.writerow([listing.doc.ticker, listing.doc.accession, statement.value, "", pdf])
            rows += 1
    write_atomic(path, buffer.getvalue().encode("utf-8"))
    return path, rows
