"""Command-line entry point: sec-sync, build-dataset, send-emails, worker, eval and more."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import Engine, distinct, func, select
from sqlalchemy.orm import Session

from quorum.config import ConfigError, Settings, get_settings
from quorum.db.models import Company, SecFiling, XbrlFact
from quorum.db.session import get_engine, get_session, init_db
from quorum.logging_setup import setup_logging
from quorum.sec.client import SecClient
from quorum.sec.facts import load_field_concept_map, sync_facts
from quorum.sec.registry import UniverseError, load_registry, mark_universe
from quorum.sec.submissions import sync_submissions

logger = logging.getLogger(__name__)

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = get_settings()
        setup_logging(settings.paths.logs_dir)
        return args.handler(args, settings)
    except (ConfigError, UniverseError) as exc:
        logger.error("%s", exc)
        return EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
