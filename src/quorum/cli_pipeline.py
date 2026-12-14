"""CLI commands for the pipeline: worker, run-once, reprocess and reset-demo (registered by cli.build_parser)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

from quorum.config import Settings
from quorum.db.session import get_engine, init_db
from quorum.db.status import EmailSource, PacketStatus
from quorum.pipeline.orchestrator import STAGE_NAMES, ReprocessError, reprocess
from quorum.pipeline.reset import reset_pipeline
from quorum.pipeline.worker import RoundResult, run_round, run_worker

# Not __name__: see cli.py (the console filter shows INFO only from "quorum.cli").
logger = logging.getLogger("quorum.cli")

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_CONFIG = 2

SOURCES = [s.value for s in EmailSource]
RESET_ANSWER = "yes"


def format_round(result: RoundResult) -> list[str]:
    lines = [f"round: {result}"]
    if result.ingest is not None:
        lines += [f"  email {f.uid}: {f.message}" for f in result.ingest.failures]
    lines += [
        f"  packet {o.packet_id}: FAILED at {o.failed_stage or 'processing'}: {o.error}" for o in result.failed_packets
    ]
    if result.excel_rows is not None:
        lines.append(f"  extractions.xlsx: {result.excel_rows} 10-K rows")
    return lines


def _log_lines(lines: list[str]) -> None:
    for line in lines:
        logger.info(line)


def _cmd_run_once(args: argparse.Namespace, settings: Settings) -> int:
    result = run_round(settings, get_engine(), args.source)
    _log_lines(format_round(result))
    return EXIT_OK if result.ok else EXIT_FAILURES


def _cmd_worker(args: argparse.Namespace, settings: Settings) -> int:
    logger.info("worker: source %s, every %ss%s; Ctrl+C stops after the current packet",
                args.source, args.interval, " (once)" if args.once else "")
    try:
        rounds = run_worker(settings, get_engine(), args.source, args.interval, once=args.once)
    except KeyboardInterrupt:
        logger.warning("worker: interrupted; an unfinished stage was rolled back and resumes on the next run")
        return EXIT_FAILURES
    for result in rounds[-1:]:
        _log_lines(format_round(result))
    if args.once:
        return EXIT_OK if rounds and rounds[0].ok else EXIT_FAILURES
    return EXIT_OK


def _cmd_reprocess(args: argparse.Namespace, settings: Settings) -> int:
    engine = get_engine()
    init_db(engine)
    try:
        outcome = reprocess(settings, engine, args.packet, args.from_stage)
    except (LookupError, ReprocessError) as exc:
        logger.error("reprocess: %s", exc)
        return EXIT_FAILURES
    ran = ", ".join(outcome.stages) or "nothing"
    if outcome.status == PacketStatus.ROUTED:
        logger.info("reprocess: packet %s ROUTED (ran %s)", args.packet, ran)
        return EXIT_OK
    logger.error("reprocess: packet %s FAILED at %s: %s (ran %s)", args.packet, outcome.failed_stage, outcome.error, ran)
    return EXIT_FAILURES


def _cmd_reset_demo(args: argparse.Namespace, settings: Settings, ask: Callable[[str], str] = input) -> int:
    if not args.yes:
        prompt = (
            f"This deletes every email, packet, document, extraction (human corrections included), reconciliation, "
            f"assignment and pipeline event in {settings.paths.db_path}, and empties {settings.paths.inbox_dir} and "
            f"{settings.paths.processed_dir}. Companies, SEC filings and XBRL facts are kept. "
            f"Type '{RESET_ANSWER}' to continue: "
        )
        try:
            answer = ask(prompt)
        except EOFError:
            answer = ""
        if answer.strip().lower() != RESET_ANSWER:
            logger.info("reset-demo: cancelled; nothing was changed")
            return EXIT_FAILURES
    result = reset_pipeline(settings, get_engine())
    logger.info("reset-demo: cleared %d rows", sum(result.rows.values()))
    _log_lines([f"  {table}: {count} rows" for table, count in result.rows.items()])
    _log_lines([f"  {folder}: {count} files" for folder, count in result.files.items()])
    logger.info("reset-demo: kept companies, sec_filings, xbrl_facts and config/analysts.csv")
    return EXIT_OK


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def add_pipeline_commands(commands: argparse._SubParsersAction) -> None:
    worker = commands.add_parser("worker", help="Poll for mail and run every pending packet through the pipeline.")
    worker.add_argument("--source", choices=SOURCES, required=True)
    worker.add_argument("--interval", type=_positive_float, default=20, help="Seconds between rounds (default 20).")
    worker.add_argument("--once", action="store_true", help="Run a single round and exit.")
    worker.set_defaults(handler=_cmd_worker)

    once = commands.add_parser("run-once", help="One round: ingest, process pending packets, Excel, heartbeat.")
    once.add_argument("--source", choices=SOURCES, required=True)
    once.set_defaults(handler=_cmd_run_once)

    again = commands.add_parser("reprocess", help="Re-run one packet from a stage through route.")
    again.add_argument("--packet", type=_positive_int, required=True, metavar="ID")
    again.add_argument("--from-stage", choices=STAGE_NAMES, required=True)
    again.set_defaults(handler=_cmd_reprocess)

    reset = commands.add_parser(
        "reset-demo", help="Delete all pipeline rows and working files; keep SEC reference data."
    )
    reset.add_argument("--yes", action="store_true", help="Do not ask for confirmation.")
    reset.set_defaults(handler=_cmd_reset_demo)
