"""Command-line entry point: sec-sync, build-dataset, send-emails, ingest, split, train, eval and the pipeline
(worker, run-once, reprocess, reset-demo in cli_pipeline)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import Engine, distinct, func, select
from sqlalchemy.orm import Session

from quorum.cli_extract import add_extraction_commands
from quorum.cli_pipeline import add_pipeline_commands
from quorum.cli_results import add_results_commands
from quorum.config import ConfigError, Settings, get_settings
from quorum.db.models import Company, Packet, SecFiling, XbrlFact
from quorum.db.session import get_engine, get_session, init_db
from quorum.db.status import EmailSource, PacketStatus
from quorum.eval.classify_eval import eval_classify, format_classify_eval
from quorum.eval.dataset_stats import compute_stats, format_stats
from quorum.eval.split_diagnose import DEFAULT_TOP as DIAGNOSE_TOP
from quorum.eval.split_diagnose import METHODS as DIAGNOSE_METHODS
from quorum.eval.split_diagnose import diagnose, diagnose_oof
from quorum.eval.split_eval import evaluate_split, format_split_eval
from quorum.eval.train_classifier import format_train_result as format_classifier_result
from quorum.eval.train_classifier import train_classifier
from quorum.eval.train_splitter import format_train_result, train_splitter
from quorum.ingest.run import IngestSummary, run_ingest
from quorum.ingest.sources import EmlFolderSource, ImapSource, MailSource, SourceError
from quorum.logging_setup import setup_logging
from quorum.pipeline.stages import OUTCOME_FAILED, OUTCOME_SPLIT, SplitOutcome, split_packet
from quorum.sec.client import SecClient
from quorum.sec.facts import load_field_concept_map, sync_facts
from quorum.sec.registry import UniverseError, load_registry, mark_universe
from quorum.sec.submissions import sync_submissions
from quorum.simulator.download import DownloadResult, run_download
from quorum.simulator.files import DatasetError, Row
from quorum.simulator.mailer import MODES, SendResult, send_emails
from quorum.simulator.packets import (
    KIND_BUNDLE,
    KIND_FULL,
    KIND_SINGLE,
    SPLIT_TEST,
    SPLIT_TRAIN,
    PacketsResult,
    build_packets,
)
from quorum.simulator.render import RenderResult, render_catalog
from quorum.split import check_processed_dir, get_splitter

# Not __name__: under `python -m quorum.cli` that is "__main__", and the console filter only shows
# INFO from "quorum.cli". Progress callbacks (_render_progress) log through this same logger.
logger = logging.getLogger("quorum.cli")

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_CONFIG = 2


@dataclass(frozen=True)
class Failure:
    ticker: str
    step: str
    message: str


@dataclass
class SyncSummary:
    processed: int = 0
    universe_count: int = 0
    ten_k_filings: int = 0
    companies_with_assets: int = 0
    companies_with_revenue: int = 0
    elapsed_seconds: float = 0.0
    failures: list[Failure] = field(default_factory=list)


# --------------------------------------------------------------------------- sec-sync


def _company_counts(session: Session, cik: str) -> tuple[dict[str, int], int]:
    forms = dict(
        session.execute(
            select(SecFiling.form, func.count()).where(SecFiling.cik == cik).group_by(SecFiling.form)
        ).all()
    )
    facts = session.scalar(select(func.count()).select_from(XbrlFact).where(XbrlFact.cik == cik)) or 0
    return forms, facts


def progress_line(index: int, total: int, ticker: str, forms: dict[str, int], facts: int) -> str:
    return (
        f"[{index}/{total}] {ticker}: {forms.get('10-K', 0)} 10-K, {forms.get('10-Q', 0)} 10-Q, "
        f"{forms.get('8-K', 0)} 8-K, {facts:,} facts"
    )


def _universe_stats(session: Session, revenue_concepts: Sequence[str]) -> tuple[int, int, int, int]:
    universe = select(Company.cik).where(Company.in_universe.is_(True))
    count = session.scalar(select(func.count()).select_from(universe.subquery())) or 0
    ten_k = (
        session.scalar(select(func.count()).where(SecFiling.form == "10-K", SecFiling.cik.in_(universe))) or 0
    )

    def companies_with(concepts: Sequence[str]) -> int:
        stmt = select(func.count(distinct(XbrlFact.cik))).where(
            XbrlFact.concept.in_(concepts), XbrlFact.cik.in_(universe)
        )
        return session.scalar(stmt) or 0

    return count, ten_k, companies_with(["Assets"]), companies_with(revenue_concepts)


def _run_step(
    engine: Engine, ticker: str, step: str, action: Callable[[Session], object], failures: list[Failure]
) -> None:
    """Run one sync step in its own transaction; record and log any failure instead of raising."""
    try:
        with get_session(engine) as session:
            action(session)
    except Exception as exc:  # one company must never stop the run
        logger.exception("%s: %s failed", ticker, step)
        failures.append(Failure(ticker, step, f"{type(exc).__name__}: {exc}"))


def run_sec_sync(
    settings: Settings, client: SecClient, engine: Engine, only: Sequence[str] | None = None
) -> SyncSummary:
    """Load the registry, mark the universe, then sync submissions and facts per universe company."""
    started = time.monotonic()
    summary = SyncSummary()
    init_db(engine)

    with get_session(engine) as session:
        registry = load_registry(client, session)
        mark_universe(session, settings.paths.companies_csv, registry.ticker_to_cik)

    with get_session(engine) as session:
        companies = [
            (c.ticker, c.cik)
            for c in session.scalars(
                select(Company).where(Company.in_universe.is_(True)).order_by(Company.ticker)
            )
        ]

    if only:
        wanted = [t.upper() for t in only]
        in_universe = {t for t, _ in companies}
        unknown = sorted(set(wanted) - in_universe)
        if unknown:
            raise UniverseError(f"Not in the universe ({settings.paths.companies_csv}): {', '.join(unknown)}")
        companies = [(t, cik) for t, cik in companies if t in set(wanted)]

    total = len(companies)
    logger.info("sec-sync: %d companies to sync", total)
    for index, (ticker, cik) in enumerate(companies, start=1):
        failed_before = len(summary.failures)
        # The two steps are independent, so facts still sync when submissions fail (and vice versa).
        _run_step(
            engine, ticker, "submissions", lambda s, c=cik: sync_submissions(client, s, c), summary.failures
        )
        _run_step(engine, ticker, "facts", lambda s, c=cik: sync_facts(client, s, c), summary.failures)

        new_failures = summary.failures[failed_before:]
        if new_failures:
            steps = ", ".join(f.step for f in new_failures)
            logger.info("[%d/%d] %s: FAILED at %s: %s", index, total, ticker, steps, new_failures[0].message)
        else:
            with get_session(engine) as session:
                forms, facts = _company_counts(session, cik)
            logger.info(progress_line(index, total, ticker, forms, facts))
        summary.processed += 1

    revenue_concepts = load_field_concept_map(settings.paths.field_concepts).get("revenue", [])
    with get_session(engine) as session:
        (
            summary.universe_count,
            summary.ten_k_filings,
            summary.companies_with_assets,
            summary.companies_with_revenue,
        ) = _universe_stats(session, revenue_concepts)
    summary.elapsed_seconds = time.monotonic() - started
    return summary


def format_summary(summary: SyncSummary) -> list[str]:
    lines = [
        f"sec-sync finished in {summary.elapsed_seconds:.1f}s ({summary.processed} companies synced)",
        f"  companies in universe:         {summary.universe_count}",
        f"  10-K filings:                  {summary.ten_k_filings:,}",
        f"  companies with Assets facts:   {summary.companies_with_assets}",
        f"  companies with revenue facts:  {summary.companies_with_revenue}",
        f"  failures:                      {len(summary.failures)}",
    ]
    lines += [f"    {f.ticker} ({f.step}): {f.message}" for f in summary.failures]
    return lines


def _cmd_sec_sync(args: argparse.Namespace, settings: Settings) -> int:
    summary = run_sec_sync(settings, SecClient(settings), get_engine(), only=args.only)
    for line in format_summary(summary):
        logger.info(line)
    return EXIT_FAILURES if summary.failures else EXIT_OK


# --------------------------------------------------------------------------- build-dataset

BUILD_STEPS = ("download", "render", "packets")


def format_download_summary(result: DownloadResult) -> list[str]:
    lines = [
        (
            f"download: {result.filings} filings, {result.documents} documents "
            f"({result.downloaded} downloaded, {result.already_on_disk} already on disk), "
            f"{len(result.failures)} failures"
        )
    ]
    lines += [f"  {f.ticker} {f.accession}: {f.message}" for f in result.failures]
    return lines


def format_render_summary(result: RenderResult) -> list[str]:
    return [
        (
            f"render: {result.total} documents ({result.rendered} rendered, {result.copied} copied, "
            f"{result.existing} already on disk), {result.skipped_too_long} too long, {result.failed} failed, "
            f"{result.blocked_requests} remote requests blocked"
        )
    ]


def format_packets_summary(result: PacketsResult) -> list[str]:
    lines = [
        (
            f"packets: {result.full} full, {result.bundle} bundle, {result.single} single, "
            f"{result.dropped} dropped as too large, {result.pages:,} pages; companies "
            f"{result.companies.get(SPLIT_TRAIN, 0)} train / {result.companies.get(SPLIT_TEST, 0)} test"
        ),
        f"  manifest check: {'OK' if not result.errors else f'{len(result.errors)} problem(s)'}",
    ]
    lines += [f"    {error}" for error in result.errors]
    return lines


def _render_progress(index: int, total: int, row: Row, status: str) -> None:
    logger.info(
        "render [%d/%d] %s %s %s: %s", index, total, row["ticker"], row["accession"], row["raw_type"], status
    )


def run_build_dataset(
    settings: Settings,
    step: str = "all",
    only: Sequence[str] | None = None,
    engine: Engine | None = None,
    client: SecClient | None = None,
) -> int:
    """Run the dataset build steps in order and log a summary per step. Returns the exit code."""
    steps = BUILD_STEPS if step == "all" else (step,)
    failed = False
    if "download" in steps:
        engine = engine or get_engine()
        init_db(engine)
        with get_session(engine) as session:
            downloaded = run_download(session, client or SecClient(settings), settings, only)
        _log_lines(format_download_summary(downloaded))
        failed |= bool(downloaded.failures)
    if "render" in steps:
        rendered = render_catalog(settings, only, progress=_render_progress)
        _log_lines(format_render_summary(rendered))
        failed |= rendered.failed > 0
    if "packets" in steps:
        if only:
            logger.info("packets: --only ignored; packets are always rebuilt from every rendered document")
        packets = build_packets(settings)
        _log_lines(format_packets_summary(packets))
        failed |= bool(packets.errors)
    return EXIT_FAILURES if failed else EXIT_OK


def _cmd_build_dataset(args: argparse.Namespace, settings: Settings) -> int:
    return run_build_dataset(settings, args.step, args.only)


# --------------------------------------------------------------------------- send-emails / dataset-stats


def format_send_summary(result: SendResult, mode: str) -> list[str]:
    lines = [
        (
            f"send-emails ({mode}): {result.sent} sent, {result.zipped} zipped; "
            f"{result.matching} packets match the filters, {result.already_sent} were already sent"
        )
    ]
    if result.error:
        lines.append(f"  stopped: {result.error}")
    return lines


def _cmd_send_emails(args: argparse.Namespace, settings: Settings) -> int:
    result = send_emails(settings, args.n, args.mode, split=args.split, kind=args.kind)
    _log_lines(format_send_summary(result, args.mode))
    return EXIT_FAILURES if result.error else EXIT_OK


def _cmd_dataset_stats(args: argparse.Namespace, settings: Settings) -> int:
    stats = compute_stats(settings)
    _log_lines(format_stats(stats))
    return EXIT_FAILURES if stats.errors else EXIT_OK


# --------------------------------------------------------------------------- ingest


def format_ingest_summary(summary: IngestSummary, source: str) -> list[str]:
    lines = [
        (
            f"ingest ({source}): {summary.emails_seen} emails seen, {summary.emails_new} new, "
            f"{summary.emails_duplicate} duplicate, {len(summary.failures)} failed"
        ),
        (
            f"  attachments: {summary.attachments_saved} saved, {summary.duplicate_files} duplicate files, "
            f"{summary.pdfs} PDFs, {summary.zips} zips ({summary.zips_rejected} rejected)"
        ),
        f"  packets: {summary.packets_received} received, {summary.packets_failed} failed",
    ]
    lines += [f"    {f.uid}: {f.message}" for f in summary.failures]
    return lines


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    source: MailSource
    if args.source == EmailSource.IMAP:
        source = ImapSource(settings, since_days=args.since_days)
    else:
        if args.since_days is not None:
            logger.info("ingest: --since-days only applies to --source imap; ignored")
        source = EmlFolderSource(settings)
    try:
        summary = run_ingest(settings, source, get_engine())
    except SourceError as exc:
        logger.error("ingest (%s): %s", args.source, exc)
        return EXIT_FAILURES
    _log_lines(format_ingest_summary(summary, args.source))
    return EXIT_FAILURES if summary.failures else EXIT_OK


# --------------------------------------------------------------------------- splitting


def _packet_progress(verb: str) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        logger.info("%s: %d/%d packets", verb, done, total)

    return report


def _cmd_train_splitter(args: argparse.Namespace, settings: Settings) -> int:
    result = train_splitter(settings, progress=_packet_progress("train-splitter features"), log=logger.info)
    _log_lines(format_train_result(result))
    return EXIT_OK


def _cmd_diagnose_split(args: argparse.Namespace, settings: Settings) -> int:
    def scan_progress(done: int, total: int) -> None:
        logger.info("diagnose-split EDGAR scan: %d/%d rendered documents", done, total)

    if args.oof:
        result = diagnose_oof(settings, args.top, args.method, args.edgar_scan, progress=scan_progress)
    else:
        result = diagnose(settings, args.packet, args.method, args.edgar_scan, progress=scan_progress)
    _log_lines(result.lines)
    logger.info("diagnose-split: report %s", result.report_path)
    if result.unknown:
        logger.error("diagnose-split: unknown packet ids: %s", ", ".join(result.unknown))
        return EXIT_FAILURES
    return EXIT_OK


def _cmd_eval_split(args: argparse.Namespace, settings: Settings) -> int:
    result = evaluate_split(settings, progress=_packet_progress("eval-split features"))
    _log_lines(format_split_eval(result))
    return EXIT_FAILURES if result.errors else EXIT_OK


# --------------------------------------------------------------------------- classification


def _cmd_train_classifier(args: argparse.Namespace, settings: Settings) -> int:
    result = train_classifier(settings, progress=_packet_progress("train-classifier text"), log=logger.info)
    _log_lines(format_classifier_result(result))
    return EXIT_OK


def _cmd_eval_classify(args: argparse.Namespace, settings: Settings) -> int:
    result = eval_classify(settings, progress=_packet_progress("eval-classify text"))
    _log_lines(format_classify_eval(result))
    return EXIT_FAILURES if result.errors else EXIT_OK


def format_split_summary(outcomes: Sequence[SplitOutcome], method: str) -> list[str]:
    split = [o for o in outcomes if o.outcome == OUTCOME_SPLIT]
    others = [o for o in outcomes if o.outcome != OUTCOME_SPLIT]
    failed = sum(1 for o in others if o.outcome == OUTCOME_FAILED)
    lines = [
        (
            f"split ({method}): {len(outcomes)} packets, {len(split)} split into "
            f"{sum(o.documents for o in split)} documents, {failed} failed, "
            f"{len(others) - failed} skipped or missing"
        )
    ]
    lines += [f"  packet {o.packet_id}: {o.outcome}: {o.message}" for o in others]
    return lines


def run_split(
    settings: Settings, engine: Engine, packet_ids: Sequence[int] | None = None
) -> list[SplitOutcome]:
    """Split the given packets (None = every RECEIVED packet), one transaction per packet."""
    check_processed_dir(settings)
    init_db(engine)
    if packet_ids is None:
        with get_session(engine) as session:
            packet_ids = list(
                session.scalars(
                    select(Packet.id).where(Packet.status == PacketStatus.RECEIVED).order_by(Packet.id)
                )
            )
    splitter = get_splitter(settings)
    outcomes = []
    for index, packet_id in enumerate(packet_ids, start=1):
        with get_session(engine) as session:
            outcome = split_packet(session, packet_id, settings, splitter)
        outcomes.append(outcome)
        if outcome.outcome == OUTCOME_SPLIT:
            detail = f"{outcome.documents} documents"
        else:
            detail = f"{outcome.outcome.upper()}: {outcome.message}"
        logger.info("[%d/%d] packet %s: %s", index, len(packet_ids), packet_id, detail)
    return outcomes


def _cmd_split(args: argparse.Namespace, settings: Settings) -> int:
    outcomes = run_split(settings, get_engine(), None if args.all else args.packet)
    if not outcomes:
        logger.info("split: no RECEIVED packets to split")
        return EXIT_OK
    method = get_splitter_method(outcomes, settings)
    _log_lines(format_split_summary(outcomes, method))
    return EXIT_OK if all(o.outcome == OUTCOME_SPLIT for o in outcomes) else EXIT_FAILURES


def get_splitter_method(outcomes: Sequence[SplitOutcome], settings: Settings) -> str:
    """The method that actually ran (after any fallback), else the configured one."""
    return next((o.method for o in outcomes if o.method), settings.split.method)


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {value}")
    return value


def _log_lines(lines: Sequence[str]) -> None:
    for line in lines:
        logger.info(line)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


# --------------------------------------------------------------------------- entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m quorum.cli", description="Quorum command line.")
    commands = parser.add_subparsers(dest="command", required=True)

    sec_sync = commands.add_parser("sec-sync", help="Sync the SEC registry, filings and XBRL facts.")
    sec_sync.add_argument(
        "--only",
        nargs="+",
        metavar="TICKER",
        type=str.upper,
        help="Sync only these universe tickers (registry and universe are still refreshed).",
    )
    sec_sync.set_defaults(handler=_cmd_sec_sync)

    build = commands.add_parser("build-dataset", help="Download, render and assemble the demo packets.")
    build.add_argument(
        "--step", choices=(*BUILD_STEPS, "all"), default="all", help="Run one step (default: all)."
    )
    build.add_argument(
        "--only",
        nargs="+",
        metavar="TICKER",
        type=str.upper,
        help="Download/render only these tickers and merge them into the existing files.",
    )
    build.set_defaults(handler=_cmd_build_dataset)

    send = commands.add_parser("send-emails", help="Email packets (smtp) or write them as .eml files (eml).")
    send.add_argument("--n", type=_positive_int, required=True, help="How many unsent packets to send.")
    send.add_argument("--mode", choices=MODES, required=True)
    send.add_argument("--split", choices=(SPLIT_TRAIN, SPLIT_TEST))
    send.add_argument("--kind", choices=(KIND_FULL, KIND_BUNDLE, KIND_SINGLE))
    send.set_defaults(handler=_cmd_send_emails)

    ingest = commands.add_parser(
        "ingest", help="Store new emails, attachments and packets from a mail source."
    )
    ingest.add_argument("--source", choices=[s.value for s in EmailSource], required=True)
    ingest.add_argument(
        "--since-days",
        type=_non_negative_int,
        help="IMAP only: emails from the last N days (default: ingest.since_days).",
    )
    ingest.set_defaults(handler=_cmd_ingest)

    stats = commands.add_parser("dataset-stats", help="Packet statistics and manifest validation.")
    stats.set_defaults(handler=_cmd_dataset_stats)

    train = commands.add_parser("train-splitter", help="Train the pairwise splitter on the train packets.")
    train.set_defaults(handler=_cmd_train_splitter)

    evaluate = commands.add_parser(
        "eval-split", help="Evaluate every available splitter on the test packets."
    )
    evaluate.set_defaults(handler=_cmd_eval_split)

    train_cls = commands.add_parser(
        "train-classifier", help="Train the document-type classifier on the train documents."
    )
    train_cls.set_defaults(handler=_cmd_train_classifier)

    eval_cls = commands.add_parser(
        "eval-classify", help="Evaluate the document-type classifier on the test documents (run once)."
    )
    eval_cls.set_defaults(handler=_cmd_eval_classify)

    diagnose_cmd = commands.add_parser(
        "diagnose-split",
        help="Explain split errors on manifest packets; write reports/split_error_analysis.md.",
    )
    which_packets = diagnose_cmd.add_mutually_exclusive_group(required=True)
    which_packets.add_argument(
        "--packet",
        nargs="+",
        metavar="ID",
        help="Manifest packets (test packets: use sparingly), e.g. pkt_0112.",
    )
    which_packets.add_argument(
        "--oof", action="store_true", help="The train packets with the most out-of-fold errors (preferred)."
    )
    diagnose_cmd.add_argument(
        "--top", type=_positive_int, default=DIAGNOSE_TOP, help="With --oof: packets per method (default 5)."
    )
    diagnose_cmd.add_argument(
        "--method", choices=DIAGNOSE_METHODS, help="One method (default: every available)."
    )
    diagnose_cmd.add_argument(
        "--edgar-scan",
        action="store_true",
        help="Also count EDGAR wrapper lines in all rendered documents (reports/edgar_header_artifact.json).",
    )
    diagnose_cmd.set_defaults(handler=_cmd_diagnose_split)

    split = commands.add_parser("split", help="Split packets into documents.")
    which = split.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--packet", nargs="+", type=_positive_int, metavar="ID", help="Packet ids to (re-)split."
    )
    which.add_argument("--all", action="store_true", help="Every RECEIVED packet in the database.")
    split.set_defaults(handler=_cmd_split)

    add_extraction_commands(commands)
    add_pipeline_commands(commands)
    add_results_commands(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
        setup_logging(settings.paths.logs_dir)
        return args.handler(args, settings)
    except (ConfigError, UniverseError, DatasetError) as exc:
        logger.error("%s", exc)
        return EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
