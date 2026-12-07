"""Tests for the split, train-splitter and eval-split CLI commands (in-process, tmp_path only)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from sqlalchemy import Engine

from quorum import cli
from quorum.config import Settings, SplitSettings
from quorum.db.status import PacketStatus
from split_support import (
    add_packet,
    annual_filing,
    documents_of,
    full_packet,
    packet_docs,
    packet_row,
    write_manifest,
)


@pytest.fixture
def run_cli(monkeypatch: pytest.MonkeyPatch, db_engine: Engine, caplog: pytest.LogCaptureFixture):
    def run(settings: Settings, *argv: str) -> tuple[int, list[str]]:
        monkeypatch.setattr(cli, "get_settings", lambda: settings)
        monkeypatch.setattr(cli, "setup_logging", lambda _log_dir: Path("unused"))
        monkeypatch.setattr(cli, "get_engine", lambda: db_engine)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="quorum.cli"):
            code = cli.main(list(argv))
        return code, [r.getMessage() for r in caplog.records if r.name == "quorum.cli"]

    return run


def rules(settings: Settings) -> Settings:
    return settings.model_copy(update={"split": SplitSettings(method="rules")})


def test_split_all_splits_received_packets(sec_settings: Settings, db_engine: Engine, run_cli) -> None:
    settings = rules(sec_settings)
    pages = packet_docs(annual_filing("ACME"))[0]
    first = add_packet(db_engine, settings, pages)
    second = add_packet(db_engine, settings, pages)
    done = add_packet(db_engine, settings, pages, status=PacketStatus.ROUTED)

    code, lines = run_cli(settings, "split", "--all")

    assert code == cli.EXIT_OK
    assert "split (rules): 2 packets, 2 split into 8 documents, 0 failed, 0 skipped or missing" in lines
    assert f"[1/2] packet {first}: 4 documents" in lines
    assert len(documents_of(db_engine, second)) == 4
    assert packet_row(db_engine, done).status == PacketStatus.ROUTED


def test_split_nothing_to_do(sec_settings: Settings, run_cli) -> None:
    code, lines = run_cli(rules(sec_settings), "split", "--all")
    assert code == cli.EXIT_OK
    assert "split: no RECEIVED packets to split" in lines


def test_split_packet_ids_with_missing_and_skipped(
    sec_settings: Settings, db_engine: Engine, run_cli
) -> None:
    settings = rules(sec_settings)
    pages = packet_docs(annual_filing("ACME"))[0]
    ok = add_packet(db_engine, settings, pages)
    failed = add_packet(db_engine, settings, pages, status=PacketStatus.FAILED)

    code, lines = run_cli(settings, "split", "--packet", str(ok), str(failed), "99")

    assert code == cli.EXIT_FAILURES
    assert "split (rules): 3 packets, 1 split into 4 documents, 0 failed, 2 skipped or missing" in lines
    assert "  packet 99: missing: packet not found" in lines


def test_split_rerun_of_split_packet(sec_settings: Settings, db_engine: Engine, run_cli) -> None:
    settings = rules(sec_settings)
    packet_id = add_packet(db_engine, settings, packet_docs(annual_filing("ACME"))[0])
    assert run_cli(settings, "split", "--packet", str(packet_id))[0] == cli.EXIT_OK
    assert run_cli(settings, "split", "--packet", str(packet_id))[0] == cli.EXIT_OK
    assert len(documents_of(db_engine, packet_id)) == 4


def test_split_failure_exit_code(sec_settings: Settings, db_engine: Engine, run_cli) -> None:
    settings = rules(sec_settings)
    packet_id = add_packet(db_engine, settings, packet_docs(annual_filing("ACME"))[0])
    (settings.paths.inbox_dir / "1" / "1_scan.pdf").unlink()

    code, lines = run_cli(settings, "split", "--all")

    assert code == cli.EXIT_FAILURES
    assert any(line.startswith(f"  packet {packet_id}: failed: split: ") for line in lines)


def test_split_config_error(sec_settings: Settings, run_cli, tmp_path: Path) -> None:
    paths = sec_settings.paths.model_copy(update={"processed_dir": tmp_path / "outside"})
    code, _lines = run_cli(sec_settings.model_copy(update={"paths": paths}), "split", "--all")
    assert code == cli.EXIT_CONFIG


def test_split_needs_packet_or_all() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["split"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["split", "--all", "--packet", "1"])


def test_train_and_eval_commands(sec_settings: Settings, run_cli) -> None:
    write_manifest(
        sec_settings,
        [full_packet(f"pkt_{i:04d}", "train", t) for i, t in enumerate(("AAA", "BBB", "CCC"), start=1)]
        + [full_packet("pkt_0004", "test", "TTT")],
    )

    code, lines = run_cli(sec_settings, "train-splitter")
    assert code == cli.EXIT_OK
    assert "train-splitter features: 3/3 packets" in lines
    assert any(line.startswith("train-splitter: 3 company folds") for line in lines)
    assert any("recommended split.method" in line for line in lines)
    assert any("variant baseline: out-of-fold F1" in line for line in lines)

    code, lines = run_cli(sec_settings, "eval-split")
    assert code == cli.EXIT_OK
    assert lines[-1].startswith("  worst hybrid:")
    assert any(line.strip().startswith("pairwise  all") for line in lines)
    assert (sec_settings.project_root / "reports" / "split_eval.json").is_file()


def test_eval_split_reports_unreadable_packets(sec_settings: Settings, run_cli) -> None:
    write_manifest(sec_settings, [full_packet("pkt_0001", "test", "TTT")])
    (sec_settings.paths.packets_dir / "pdf" / "pkt_0001.pdf").unlink()
    code, lines = run_cli(sec_settings, "eval-split")
    assert code == cli.EXIT_FAILURES
    assert any("error: pkt_0001" in line for line in lines)


def test_train_and_eval_without_manifest(sec_settings: Settings, run_cli) -> None:
    assert run_cli(sec_settings, "train-splitter")[0] == cli.EXIT_CONFIG
    assert run_cli(sec_settings, "eval-split")[0] == cli.EXIT_CONFIG
