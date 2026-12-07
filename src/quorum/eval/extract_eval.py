"""Field extraction accuracy on the 10-Ks of one split, against the SEC XBRL values of each manifest accession.

The 10-Ks are the true documents cut from the packets by the manifest (end-to-end accuracy comes in Phase 10).
SEC values and the match decision reuse Phase 7's facts_check.sec_value and compare. The train report
(reports/extract_eval_train.json) is the one to tune patterns on; the test report (reports/extract_eval.json) is
meant to be produced once. Each miss is labelled page_finder or row_matching, with the rows where the SEC value
is actually printed, so synonyms can be tuned from the report.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pymupdf
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import SecFiling
from quorum.db.status import FieldCheckStatus
from quorum.eval.dataset_stats import load_manifest
from quorum.eval.statement_pages_eval import Labels, load_labels
from quorum.eval.tenk_docs import TenkDoc, labels_path, reports_dir, tenk_documents, write_report
from quorum.extract.normalize import find_multiplier, printed_amount
from quorum.extract.schema import (
    COVER_FIELDS,
    FIELD_STATEMENT,
    NUMERIC_FIELDS,
    PER_SHARE_FIELDS,
    DocumentExtraction,
)
from quorum.extract.stage import extract_pages
from quorum.extract.tables import ParsedTable, read_table
from quorum.reconcile.entity import match_entity
from quorum.reconcile.facts_check import compare, sec_value
from quorum.simulator.packets import SPLIT_TEST, SPLIT_TRAIN

logger = logging.getLogger(__name__)

REPORT_NAMES = {SPLIT_TRAIN: "extract_eval_train.json", SPLIT_TEST: "extract_eval.json"}
CAUSE_PAGE_FINDER = "page_finder"
CAUSE_ROW_MATCHING = "row_matching"
MAX_LOCATIONS = 5
FALLBACK_MULTIPLIERS = (Decimal(10**6), Decimal(1000), Decimal(1))
MISSES = (FieldCheckStatus.MISMATCH, FieldCheckStatus.NOT_EXTRACTED)


@dataclass
class ExtractEval:
    report: dict[str, Any]
    path: Path
    errors: list[dict[str, str]] = field(default_factory=list)


def value_locations(
    pdf: pymupdf.Document, doc: TenkDoc, ex: DocumentExtraction, name: str, sec: float
) -> list[dict[str, Any]]:
    """Where the SEC value is printed: statement pages of the field first, then the rest of the document. Each
    location has the document page, the row label on that line and the printed text."""
    statement = FIELD_STATEMENT[name]
    hit = ex.statements.get(statement)
    first = list(hit.pages) if hit else []
    order = first + [p for p in range(doc.start_page, doc.end_page + 1) if p not in first]
    per_share = name in PER_SHARE_FIELDS
    found: list[dict[str, Any]] = []
    for page_no in order:
        page = pdf[page_no - 1]
        if per_share:
            multipliers: tuple[Decimal, ...] = (Decimal(1),)
        else:
            stated = find_multiplier(page.get_text()) or (
                find_multiplier(pdf[page_no - 2].get_text()) if page_no > doc.start_page else None
            )
            multipliers = (stated,) if stated is not None else FALLBACK_MULTIPLIERS
        table: ParsedTable | None = None
        for multiplier in multipliers:
            needle = printed_amount(sec, multiplier, per_share)
            if needle.strip("0.,") == "":
                continue
            for rect in page.search_for(needle):
                table = table or read_table(page)
                row = table.row_at((rect.y0 + rect.y1) / 2)
                found.append(
                    {
                        "page": doc.to_document(page_no),
                        "on_statement_page": page_no in first,
                        "row_label": row.label if row is not None else None,
                        "raw_text": needle,
                    }
                )
                if len(found) >= MAX_LOCATIONS:
                    return found
    return found


def miss_cause(
    statement_pages: list[int], labelled: list[int] | None, locations: list[dict[str, Any]]
) -> str:
    """page_finder when the statement was not found, the found pages miss the labelled ones, or the SEC value is
    not printed on the found pages; else row_matching."""
    if not statement_pages:
        return CAUSE_PAGE_FINDER
    if labelled is not None and labelled and not set(statement_pages) & set(labelled):
        return CAUSE_PAGE_FINDER
    if not any(loc["on_statement_page"] for loc in locations):
        return CAUSE_PAGE_FINDER
    return CAUSE_ROW_MATCHING


def _report_date(session: Session, doc: TenkDoc) -> date | None:
    if doc.report_date:
        return date.fromisoformat(doc.report_date)
    filing = session.get(SecFiling, doc.accession)
    return filing.report_date if filing is not None else None


def _ratio(correct: int, total: int) -> float | None:
    return round(correct / total, 4) if total else None


def evaluate_extract(
    settings: Settings,
    session: Session,
    split: str = SPLIT_TRAIN,
    progress: Callable[[int, int], None] | None = None,
) -> ExtractEval:
    """Run extract_pages on every 10-K of the split, compare with XBRL and write the split's report. Raises
    DatasetError without a manifest."""
    if split not in REPORT_NAMES:
        raise ValueError(f"split must be one of {sorted(REPORT_NAMES)}, got {split!r}")
    docs = tenk_documents(load_manifest(settings), split)
    labels: Labels = {}
    if split == SPLIT_TEST and labels_path(settings).is_file():
        labels, _tickers, _errors = load_labels(labels_path(settings))

    tolerance = settings.reconcile.report_date_tolerance_days
    statuses = [s.value for s in FieldCheckStatus]
    fields: dict[str, dict[str, int]] = {name: dict.fromkeys(statuses, 0) for name in NUMERIC_FIELDS}
    cover: dict[str, dict[str, int]] = {name: {"correct": 0, "total": 0} for name in COVER_FIELDS}
    causes = {name: {CAUSE_PAGE_FINDER: 0, CAUSE_ROW_MATCHING: 0} for name in NUMERIC_FIELDS}
    misses: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for index, doc in enumerate(docs, start=1):
        context = f"{doc.packet_id} {doc.ticker} {doc.accession}"
        try:
            report_date = _report_date(session, doc)
            if report_date is None:
                raise ValueError("no report_date in the manifest or sec_filings")
            with pymupdf.open(settings.paths.packets_dir / doc.file) as pdf:
                ex = extract_pages(pdf, doc.start_page, doc.end_page, settings=settings, log_context=context)

                def raw(name: str, ex: DocumentExtraction = ex) -> str | None:
                    found = ex.fields.get(name)
                    return found.raw_text if found is not None else None

                checks = {
                    "form_type": raw("form_type") == "10-K",
                    "period_end": raw("period_end") is not None
                    and abs((date.fromisoformat(raw("period_end") or "") - report_date).days) <= tolerance,
                    "company_name": match_entity(session, raw("company_name"), settings)[0] == doc.cik,
                }
                for name, ok in checks.items():
                    cover[name]["total"] += 1
                    cover[name]["correct"] += ok

                matched = 0
                for name in NUMERIC_FIELDS:
                    found_sec = sec_value(session, doc.cik, name, doc.accession, report_date, "10-K", settings)
                    sec = found_sec[0] if found_sec else None
                    extracted_field = ex.fields.get(name)
                    extracted = (
                        float(extracted_field.value)
                        if extracted_field is not None and extracted_field.value is not None
                        else None
                    )
                    status, rel_diff = compare(name, extracted, sec, settings)
                    fields[name][status.value] += 1
                    matched += status == FieldCheckStatus.MATCH
                    if status not in MISSES or sec is None:
                        continue
                    statement = FIELD_STATEMENT[name]
                    hit = ex.statements.get(statement)
                    pages = list(hit.pages) if hit else []
                    labelled = labels.get((doc.accession, statement))
                    locations = value_locations(pdf, doc, ex, name, sec)
                    cause = miss_cause(pages, labelled, locations)
                    causes[name][cause] += 1
                    misses.append(
                        {
                            "ticker": doc.ticker,
                            "accession": doc.accession,
                            "packet_id": doc.packet_id,
                            "field": name,
                            "status": status.value,
                            "cause": cause,
                            "extracted": extracted,
                            "sec_value": sec,
                            "rel_diff": rel_diff,
                            "matched_label": extracted_field.row_label if extracted_field else None,
                            "statement_pages": [doc.to_document(p) for p in pages],
                            "labelled_pages": labelled,
                            "seen": locations,
                        }
                    )
            documents.append(
                {
                    "ticker": doc.ticker,
                    "accession": doc.accession,
                    "packet_id": doc.packet_id,
                    "fields_matched": matched,
                    "statements_found": len(ex.statements),
                    "ex13": ex.ex13,
                }
            )
        except Exception as exc:  # one bad document is recorded and the evaluation goes on
            logger.exception("%s: extraction eval failed", context)
            errors.append({"ticker": doc.ticker, "accession": doc.accession, "error": str(exc)})
        if progress is not None:
            progress(index, len(docs))

    report: dict[str, Any] = {
        "split": split,
        "documents": len(docs),
        "evaluated_documents": len(documents),
        "fields": {
            name: {
                **{k.lower(): v for k, v in tally.items()},
                "accuracy": _ratio(
                    tally["MATCH"], tally["MATCH"] + tally["MISMATCH"] + tally["NOT_EXTRACTED"]
                ),
                "misses_page_finder": causes[name][CAUSE_PAGE_FINDER],
                "misses_row_matching": causes[name][CAUSE_ROW_MATCHING],
            }
            for name, tally in fields.items()
        },
        "cover": {
            name: {**tally, "accuracy": _ratio(tally["correct"], tally["total"])} for name, tally in cover.items()
        },
        "per_document": documents,
        "misses": misses,
        "errors": errors,
    }
    path = reports_dir(settings) / REPORT_NAMES[split]
    write_report(path, report)
    return ExtractEval(report=report, path=path, errors=errors)


def format_extract_eval(result: ExtractEval) -> list[str]:
    report = result.report
    lines = [
        f"eval-extract ({report['split']}): {report['evaluated_documents']}/{report['documents']} 10-Ks evaluated",
        f"  {'field':<22}{'match':>6}{'mism':>6}{'n/ext':>7}{'n/sec':>7}{'acc':>8}{'pages':>7}{'rows':>6}",
    ]
    for name, tally in report["fields"].items():
        acc = tally["accuracy"]
        lines.append(
            f"  {name:<22}{tally['match']:>6}{tally['mismatch']:>6}{tally['not_extracted']:>7}"
            f"{tally['not_in_sec']:>7}{'-' if acc is None else f'{acc:.1%}':>8}"
            f"{tally['misses_page_finder']:>7}{tally['misses_row_matching']:>6}"
        )
    for name, tally in report["cover"].items():
        acc = tally["accuracy"]
        lines.append(f"  {name:<22}{tally['correct']}/{tally['total']} {'-' if acc is None else f'{acc:.1%}'}")
    for error in result.errors:
        lines.append(f"  error {error['ticker']} {error['accession']}: {error['error']}")
    lines.append(f"  report: {result.path}")
    return lines

