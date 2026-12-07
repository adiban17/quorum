"""Tests for quorum.cli sec-sync. No network: SEC responses come from tests/fixtures."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select

from conftest import ENV_KEYS, RoutedGet, make_eml, pdf_bytes, write_rendered_dataset
from quorum import cli
from quorum.config import PROJECT_ROOT, PROJECT_ROOT_ENV, Settings, load_settings
from quorum.db.models import SecFiling
from quorum.db.session import get_session
from quorum.ingest.run import IngestFailure, IngestSummary
from quorum.ingest.sources import ImapError
from quorum.logging_setup import ConsoleFilter
from quorum.sec.client import SecClient
from quorum.sec.facts import companyfacts_url
from quorum.sec.registry import COMPANY_TICKERS_URL, UniverseError
from quorum.sec.submissions import SUBMISSIONS_BASE, submissions_url
from quorum.simulator.download import catalog_path, write_catalog
from quorum.simulator.mailer import SendResult
from quorum.simulator.packets import build_packets

AAPL, XYZ = "0000320193", "0000999001"


@pytest.fixture
def universe(sec_settings: Settings, routed_get: RoutedGet) -> Settings:
    """AAPL fully served; XYZ's submissions are served but its companyfacts 404."""
    csv_path = sec_settings.paths.companies_csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("ticker,sector\nXYZ,Financials\nAAPL,Technology\n")

    routed_get.add(COMPANY_TICKERS_URL, "company_tickers_sample.json")
    routed_get.add(submissions_url(AAPL), "submissions_aapl.json")
    routed_get.add(companyfacts_url(AAPL), "companyfacts_sample.json")
    routed_get.add(submissions_url(XYZ), "submissions_bank.json")
    routed_get.add(SUBMISSIONS_BASE + "CIK0000999001-submissions-001.json", "submissions_bank_page1.json")
    routed_get.add(SUBMISSIONS_BASE + "CIK0000999001-submissions-002.json", "submissions_bank_page2.json")
    return sec_settings


def _ten_ks(engine: Engine, cik: str) -> int:
    with get_session(engine) as s:
        return s.scalar(select(func.count()).where(SecFiling.cik == cik, SecFiling.form == "10-K"))


def test_progress_line_format() -> None:
    line = cli.progress_line(12, 40, "JPM", {"10-K": 3, "10-Q": 8, "8-K": 41, "10-K/A": 1}, 2310)
    assert line == "[12/40] JPM: 3 10-K, 8 10-Q, 41 8-K, 2,310 facts"
    assert cli.progress_line(1, 1, "X", {}, 0) == "[1/1] X: 0 10-K, 0 10-Q, 0 8-K, 0 facts"


def test_sec_sync_continues_past_a_failing_company(
    universe: Settings, sec_client: SecClient, db_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="quorum.cli"):
        summary = cli.run_sec_sync(universe, sec_client, db_engine)

    assert summary.processed == 2
    assert summary.universe_count == 2
    assert summary.ten_k_filings == 5  # AAPL 2 + XYZ 3 (overflow pages)
    assert summary.companies_with_assets == 1
    assert summary.companies_with_revenue == 1
    assert [(f.ticker, f.step) for f in summary.failures] == [("XYZ", "facts")]
    assert "404" in summary.failures[0].message
    assert summary.elapsed_seconds >= 0

    messages = [r.getMessage() for r in caplog.records if r.name == "quorum.cli"]
    assert "[1/2] AAPL: 2 10-K, 2 10-Q, 1 8-K, 6 facts" in messages
    assert any(m.startswith("[2/2] XYZ: FAILED at facts: SecHttpError") for m in messages)
    assert _ten_ks(db_engine, XYZ) == 3  # the facts failure did not roll back XYZ's filings


def test_sec_sync_only_filters_companies(
    universe: Settings, sec_client: SecClient, routed_get: RoutedGet, db_engine: Engine
) -> None:
    summary = cli.run_sec_sync(universe, sec_client, db_engine, only=["aapl"])

    assert summary.processed == 1
    assert summary.failures == []
    assert submissions_url(XYZ) not in routed_get.calls
    assert summary.universe_count == 2  # stats still cover the whole universe


def test_sec_sync_only_rejects_tickers_outside_universe(
    universe: Settings, sec_client: SecClient, db_engine: Engine
) -> None:
    with pytest.raises(UniverseError, match="MSFT, NOPE"):
        cli.run_sec_sync(universe, sec_client, db_engine, only=["NOPE", "MSFT"])


def test_format_summary_lists_failures() -> None:
    summary = cli.SyncSummary(
        processed=40,
        universe_count=40,
        ten_k_filings=1234,
        companies_with_assets=40,
        companies_with_revenue=39,
        elapsed_seconds=12.34,
        failures=[cli.Failure("JPM", "facts", "SecHttpError: boom")],
    )
    lines = cli.format_summary(summary)

    assert lines[0] == "sec-sync finished in 12.3s (40 companies synced)"
    assert "1,234" in lines[2]
    assert lines[-1] == "    JPM (facts): SecHttpError: boom"


# --------------------------------------------------------------------------- argument parsing / main


def test_parser_upper_cases_only() -> None:
    args = cli.build_parser().parse_args(["sec-sync", "--only", "aapl", "jpm"])
    assert args.command == "sec-sync"
    assert args.only == ["AAPL", "JPM"]
    assert cli.build_parser().parse_args(["sec-sync"]).only is None


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


@pytest.fixture
def patched_main(monkeypatch: pytest.MonkeyPatch, sec_settings: Settings, db_engine: Engine) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: sec_settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _log_dir: Path("unused"))
    monkeypatch.setattr(cli, "get_engine", lambda: db_engine)


@pytest.mark.usefixtures("patched_main")
@pytest.mark.parametrize(
    ("failures", "expected"),
    [([], cli.EXIT_OK), ([cli.Failure("JPM", "facts", "x")], cli.EXIT_FAILURES)],
)
def test_main_exit_code_reflects_failures(
    monkeypatch: pytest.MonkeyPatch, failures: list[cli.Failure], expected: int
) -> None:
    seen: dict[str, object] = {}

    def fake_run(
        settings: Settings, client: SecClient, engine: Engine, only: list[str] | None
    ) -> cli.SyncSummary:
        seen["only"] = only
        return cli.SyncSummary(failures=failures)

    monkeypatch.setattr(cli, "run_sec_sync", fake_run)

    assert cli.main(["sec-sync", "--only", "jpm"]) == expected
    assert seen["only"] == ["JPM"]


@pytest.mark.usefixtures("patched_main")
def test_main_returns_2_on_universe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> cli.SyncSummary:
        raise UniverseError("Tickers not found in the SEC registry: NOPE")

    monkeypatch.setattr(cli, "run_sec_sync", fake_run)

    assert cli.main(["sec-sync"]) == cli.EXIT_CONFIG


# --------------------------------------------------------------------------- build-dataset / send-emails / dataset-stats


@pytest.fixture
def dataset_main(monkeypatch: pytest.MonkeyPatch, dataset_settings: Settings, db_engine: Engine) -> Settings:
    settings = dataset_settings.model_copy(
        update={"mail_user": "sim@example.com", "mail_to": "inbox@example.com"}
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _log_dir: Path("unused"))
    monkeypatch.setattr(cli, "get_engine", lambda: db_engine)
    return settings


def test_parser_dataset_commands() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["build-dataset"])
    assert (args.step, args.only) == ("all", None)
    assert parser.parse_args(["build-dataset", "--step", "render", "--only", "aapl"]).only == ["AAPL"]
    args = parser.parse_args(
        ["send-emails", "--n", "5", "--mode", "eml", "--split", "test", "--kind", "bundle"]
    )
    assert (args.n, args.mode, args.split, args.kind) == (5, "eml", "test", "bundle")
    for bad in (
        ["build-dataset", "--step", "mail"],
        ["send-emails", "--n", "0", "--mode", "eml"],
        ["send-emails", "--n", "5"],
        ["send-emails", "--n", "5", "--mode", "fax"],
        ["send-emails", "--n", "5", "--mode", "eml", "--kind", "huge"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)


def test_build_dataset_all_steps_on_empty_universe(
    dataset_settings: Settings, sec_client: SecClient, db_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="quorum.cli"):
        code = cli.run_build_dataset(dataset_settings, "all", engine=db_engine, client=sec_client)

    assert code == cli.EXIT_OK
    assert "download: 0 filings" in caplog.text
    assert "render: 0 documents" in caplog.text
    assert "packets: 0 full, 0 bundle, 0 single" in caplog.text


def test_build_dataset_packets_step_and_only_note(
    dataset_main: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    write_rendered_dataset(dataset_main)

    with caplog.at_level(logging.INFO, logger="quorum.cli"):
        assert cli.main(["build-dataset", "--step", "packets", "--only", "BKA"]) == cli.EXIT_OK

    assert "--only ignored" in caplog.text
    assert "packets: 12 full, 4 bundle, 3 single" in caplog.text
    assert "manifest check: OK" in caplog.text


@pytest.mark.usefixtures("dataset_main")
def test_build_dataset_without_catalog_exits_2(caplog: pytest.LogCaptureFixture) -> None:
    assert cli.main(["build-dataset", "--step", "render"]) == cli.EXIT_CONFIG
    assert "--step download" in caplog.text


def test_build_dataset_render_failure_exits_1(dataset_main: Settings) -> None:
    write_catalog(
        catalog_path(dataset_main),
        [
            {
                "cik": "0000000001",
                "ticker": "AAA",
                "sector": "Tech",
                "accession": "0000000001-24-000001",
                "form": "10-K",
                "report_date": None,
                "sequence": 1,
                "doc_type": "10-K",
                "raw_type": "10-K",
                "filename": "gone.pdf",
                "path": "0000000001-24-000001/001_10-K_gone.pdf",
                "is_main": True,
            }
        ],
    )
    assert cli.main(["build-dataset", "--step", "render"]) == cli.EXIT_FAILURES


def test_send_emails_and_dataset_stats(dataset_main: Settings, caplog: pytest.LogCaptureFixture) -> None:
    write_rendered_dataset(dataset_main)
    assert cli.main(["build-dataset", "--step", "packets"]) == cli.EXIT_OK

    with caplog.at_level(logging.INFO, logger="quorum.cli"):
        assert cli.main(["send-emails", "--n", "3", "--mode", "eml", "--kind", "full"]) == cli.EXIT_OK
        assert cli.main(["dataset-stats"]) == cli.EXIT_OK

    assert len(list(dataset_main.paths.eml_outbox_dir.glob("pkt_*.eml"))) == 3
    assert "send-emails (eml): 3 sent" in caplog.text
    assert "dataset: 19 packets" in caplog.text

    first = next((dataset_main.paths.packets_dir / "pdf").glob("pkt_*.pdf"))
    first.write_bytes(b"corrupt")
    assert cli.main(["dataset-stats"]) == cli.EXIT_FAILURES


@pytest.mark.usefixtures("dataset_main")
def test_send_emails_without_packets_exits_2() -> None:
    assert cli.main(["send-emails", "--n", "1", "--mode", "eml"]) == cli.EXIT_CONFIG


def test_send_emails_smtp_error_exits_1(dataset_main: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    write_rendered_dataset(dataset_main)
    cli.run_build_dataset(dataset_main, "packets")

    def fake_send(*_args: object, **_kwargs: object) -> SendResult:
        return SendResult(matching=19, sent=1, error="pkt_0002: SMTPServerDisconnected: gone")

    monkeypatch.setattr(cli, "send_emails", fake_send)
    assert cli.main(["send-emails", "--n", "2", "--mode", "smtp"]) == cli.EXIT_FAILURES


# --------------------------------------------------------------------------- ingest


def test_parser_ingest() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["ingest", "--source", "imap", "--since-days", "3"])
    assert (args.source, args.since_days) == ("imap", 3)
    assert parser.parse_args(["ingest", "--source", "eml"]).since_days is None
    for bad in (
        ["ingest"],
        ["ingest", "--source", "pop3"],
        ["ingest", "--source", "imap", "--since-days", "-1"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)


def test_ingest_eml_end_to_end(
    patched_main: None, sec_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    outbox = sec_settings.paths.eml_outbox_dir
    outbox.mkdir(parents=True)
    (outbox / "pkt_0001.eml").write_bytes(make_eml([("scan0001.pdf", pdf_bytes(2), "application/pdf")]))

    with caplog.at_level(logging.INFO, logger="quorum.cli"):
        assert cli.main(["ingest", "--source", "eml", "--since-days", "3"]) == cli.EXIT_OK

    assert "--since-days only applies to --source imap" in caplog.text
    assert "ingest (eml): 1 emails seen, 1 new, 0 duplicate, 0 failed" in caplog.text
    assert "packets: 1 received, 0 failed" in caplog.text
    assert (outbox / "done" / "pkt_0001.eml").exists()


@pytest.mark.usefixtures("patched_main")
def test_ingest_failed_email_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> IngestSummary:
        return IngestSummary(emails_seen=1, failures=[IngestFailure("x.eml", "OSError: disk full")])

    monkeypatch.setattr(cli, "run_ingest", fake_run)
    assert cli.main(["ingest", "--source", "eml"]) == cli.EXIT_FAILURES


@pytest.mark.usefixtures("patched_main")
def test_ingest_imap_without_settings_exits_2() -> None:
    assert cli.main(["ingest", "--source", "imap"]) == cli.EXIT_CONFIG


def test_ingest_imap_error_exits_1(
    patched_main: None, sec_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> IngestSummary:
        raise ImapError("IMAP login as me@example.com failed: [AUTHENTICATIONFAILED]")

    monkeypatch.setattr(cli, "run_ingest", fake_run)
    monkeypatch.setattr(cli, "ImapSource", lambda settings, since_days: object())
    assert cli.main(["ingest", "--source", "imap"]) == cli.EXIT_FAILURES


# --------------------------------------------------------------------------- console output under python -m

SUBPROCESS_YAML = """\
paths:
  data_dir: data
  db_path: data/quorum.db
  sec_cache_dir: data/sec_cache
sec:
  max_requests_per_second: 5
  timeout_seconds: 30
  retries: 3
  cache_ttl_hours: {registry: 168, submissions: 24, facts: 24}
  keep_forms: ["10-K", "10-Q", "8-K"]
dataset:
  test_companies_per_sector: 1
  bundle_packets: 4
  single_packets: 3
"""
USER_AGENT = "Test User test@example.com"


def test_cli_logger_passes_console_filter() -> None:
    assert cli.logger.name == "quorum.cli"
    record = cli.logger.makeRecord(cli.logger.name, logging.INFO, __file__, 0, "summary", None, None)
    assert ConsoleFilter().filter(record)


def test_dataset_stats_subprocess_prints_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real `python -m quorum.cli`, where the module is __main__, and read the console."""
    yaml_file = tmp_path / "config" / "settings.yaml"
    yaml_file.parent.mkdir()
    yaml_file.write_text(SUBPROCESS_YAML)
    monkeypatch.setenv("SEC_USER_AGENT", USER_AGENT)
    settings = load_settings(tmp_path / ".env", yaml_file, tmp_path)
    write_rendered_dataset(settings)
    build_packets(settings)

    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    env.update(
        {
            "SEC_USER_AGENT": USER_AGENT,
            PROJECT_ROOT_ENV: str(tmp_path),
            "PYTHONPATH": os.pathsep.join(filter(None, [str(PROJECT_ROOT / "src"), env.get("PYTHONPATH")])),
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "quorum.cli", "dataset-stats"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env=env,
        check=False,
    )

    assert result.returncode == cli.EXIT_OK, result.stderr
    assert "dataset: 19 packets" in result.stderr
    assert "manifest check: OK" in result.stderr
    assert "dataset: 19 packets" in (tmp_path / "logs" / "quorum.log").read_text()
