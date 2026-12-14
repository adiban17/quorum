"""CLI commands for 10-K extraction (Phase 5B + 6): extract-doc, eval-statement-pages, eval-extract, export-excel,
and the read-only labelling helpers list-10ks and label-template.

Kept out of cli.py so the Phase 4 branch's cli.py changes merge cleanly; cli.build_parser registers them.
Handlers log through the "quorum.cli" logger (see the CLI logger decision), the only INFO the console shows.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pymupdf

from quorum.config import Settings
from quorum.db.session import get_engine, get_session
from quorum.eval.extract_eval import evaluate_extract, format_extract_eval
from quorum.eval.statement_pages_eval import (
    evaluate_statement_pages,
    format_statement_pages_eval,
    write_label_template,
)
from quorum.eval.tenk_docs import TenkListing, list_tenks
from quorum.export.excel import default_path, export_extractions
from quorum.extract.schema import ALL_FIELDS, DocumentExtraction
from quorum.extract.stage import extract_pages
from quorum.llm.provider import get_provider
from quorum.simulator.packets import SPLIT_TEST, SPLIT_TRAIN

logger = logging.getLogger("quorum.cli")

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_CONFIG = 2


def page_range(text: str) -> tuple[int, int]:
    """ "A-B" or "A" as a 1-based inclusive (first, last) range."""
    try:
        if "-" in text:
            first, last = (int(v) for v in text.split("-", 1))
        else:
            first = last = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected A-B or A, got {text!r}") from exc
    if first < 1 or last < first:
        raise argparse.ArgumentTypeError(f"bad page range {text!r}: need 1 <= A <= B")
    return first, last


def _amount(value: Decimal) -> str:
    """391035000000 -> "391,035,000,000"; 6.08 -> "6.08"."""
    return f"{value:,.0f}" if value == value.to_integral_value() else f"{value:,}"


def format_extraction(result: DocumentExtraction, path: Path) -> list[str]:
    lines = [f"extract-doc: {path} pages {result.first_page}-{result.last_page}", "statement pages:"]
    if not result.statements:
        lines.append("  none found" + (" (statements appear to be in EX-13; not handled)" if result.ex13 else ""))
    for statement, hit in result.statements.items():
        lines.append(f"  {statement.value:<10} pages {', '.join(map(str, hit.pages))}  score {hit.score:.2f}")
    lines.append("fields:")
    for name in ALL_FIELDS:
        found = result.fields.get(name)
        if found is None:
            lines.append(f"  {name:<22} NOT FOUND")
            continue
        value = "" if found.value is None else _amount(found.value)
        lines.append(
            f"  {name:<22} {value or found.raw_text!s:<22} raw={found.raw_text!r} page={found.page_no} "
            f"conf={found.confidence} {found.method.value}"
            + (f" label={found.row_label!r}" if found.row_label else "")
        )
    return lines


def _cmd_extract_doc(args: argparse.Namespace, settings: Settings) -> int:
    path = Path(args.pdf)
    if not path.is_file():
        logger.error("extract-doc: %s not found", path)
        return EXIT_FAILURES
    with pymupdf.open(path) as pdf:
        first, last = args.pages or (1, pdf.page_count)
        if last > pdf.page_count:
            logger.error("extract-doc: %s has %d pages; %d-%d is out of range", path, pdf.page_count, first, last)
            return EXIT_FAILURES
        result = extract_pages(
            pdf, first, last, settings=settings, provider=get_provider(settings), log_context=str(path)
        )
    for line in format_extraction(result, path):
        logger.info(line)
    return EXIT_OK


def _progress(verb: str, every: int = 5) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        if done == total or done % every == 0:
            logger.info("%s: %d/%d 10-Ks", verb, done, total)

    return report


def _cmd_eval_statement_pages(args: argparse.Namespace, settings: Settings) -> int:
    result = evaluate_statement_pages(settings, progress=_progress("eval-statement-pages"))
    for line in format_statement_pages_eval(result):
        logger.info(line)
    return EXIT_FAILURES if result.errors else EXIT_OK


def _database_ready(settings: Settings, command: str) -> bool:
    if settings.paths.db_path.is_file():
        return True
    logger.error("%s: database %s not found; run sec-sync first", command, settings.paths.db_path)
    return False


def _cmd_eval_extract(args: argparse.Namespace, settings: Settings) -> int:
    if not _database_ready(settings, "eval-extract"):
        return EXIT_CONFIG
    with get_session(get_engine()) as session:
        result = evaluate_extract(settings, session, args.split, progress=_progress(f"eval-extract {args.split}"))
    for line in format_extract_eval(result):
        logger.info(line)
    return EXIT_FAILURES if result.errors else EXIT_OK


def _cmd_export_excel(args: argparse.Namespace, settings: Settings) -> int:
    if not _database_ready(settings, "export-excel"):
        return EXIT_CONFIG
    path = Path(args.out) if args.out else default_path(settings)
    with get_session(get_engine()) as session:
        rows = export_extractions(session, path)
    logger.info("export-excel: %d 10-K rows -> %s", rows, path)
    return EXIT_OK


def format_listing(listing: TenkListing) -> str:
    doc = listing.doc
    pdf = str(listing.pdf_path) if listing.pdf_path is not None else "(no rendered 10-K in rendered.jsonl)"
    pages = listing.pdf_pages if listing.pdf_pages is not None else "missing"
    return (
        f"{doc.ticker:<6} {doc.accession}  {doc.report_date or '-':<10}  {pdf}  pages={pages}  "
        f"{doc.packet_id} p{doc.start_page}-{doc.end_page}"
    )


def _cmd_list_10ks(args: argparse.Namespace, settings: Settings) -> int:
    listings = list_tenks(settings, args.split)
    for listing in listings:
        logger.info(format_listing(listing))
    logger.info("list-10ks: %d %s-split 10-Ks", len(listings), args.split)
    return EXIT_OK


def _cmd_label_template(args: argparse.Namespace, settings: Settings) -> int:
    try:
        path, rows = write_label_template(settings, force=args.force)
    except FileExistsError as exc:
        logger.error("label-template: %s", exc)
        return EXIT_FAILURES
    logger.info("label-template: %d rows (%d test 10-Ks) -> %s", rows, rows // 3, path)
    return EXIT_OK


def add_extraction_commands(commands: argparse._SubParsersAction) -> None:
    extract = commands.add_parser(
        "extract-doc", help="Dev helper: cover fields, statement pages and the 9 fields of one 10-K PDF."
    )
    extract.add_argument("--pdf", required=True, help="A PDF file (a rendered 10-K or a packet).")
    extract.add_argument("--pages", type=page_range, help="1-based page range A-B of the 10-K (default: all).")
    extract.set_defaults(handler=_cmd_extract_doc)

    pages = commands.add_parser(
        "eval-statement-pages",
        help="Statement-page accuracy on the hand-labelled test 10-Ks (reports/statement_pages_eval.json).",
    )
    pages.set_defaults(handler=_cmd_eval_statement_pages)

    evaluate = commands.add_parser(
        "eval-extract", help="Field accuracy vs SEC XBRL on one split's 10-Ks (train: tuning; test: run once)."
    )
    evaluate.add_argument("--split", choices=(SPLIT_TRAIN, SPLIT_TEST), default=SPLIT_TRAIN)
    evaluate.set_defaults(handler=_cmd_eval_extract)

    listing = commands.add_parser(
        "list-10ks", help="List a split's 10-Ks with their rendered PDF, page count and packet range (read-only)."
    )
    listing.add_argument("--split", choices=(SPLIT_TRAIN, SPLIT_TEST), required=True)
    listing.set_defaults(handler=_cmd_list_10ks)

    template = commands.add_parser(
        "label-template", help="Write data/labels/statement_pages_template.csv for the test-split 10-Ks."
    )
    template.add_argument("--force", action="store_true", help="Overwrite an existing template.")
    template.set_defaults(handler=_cmd_label_template)

    excel = commands.add_parser("export-excel", help="Write reports/extractions.xlsx, one row per 10-K.")
    excel.add_argument("--out", help="Output path (default: reports/extractions.xlsx).")
    excel.set_defaults(handler=_cmd_export_excel)
