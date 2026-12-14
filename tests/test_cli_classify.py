"""Tests for the train-classifier and eval-classify CLI commands (synthetic manifest under tmp_path)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from classify_support import documents_of_company
from quorum import cli
from quorum.classify.doc_classifier import load_classifier, model_path
from quorum.config import Settings
from quorum.eval.train_classifier import true_documents
from quorum.simulator.packets import manifest_path
from split_support import write_manifest

TRAIN = ("AAA", "BBB", "CCC", "DDD")


@pytest.fixture
def run_cli(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    def run(settings: Settings, *argv: str) -> tuple[int, list[str]]:
        monkeypatch.setattr(cli, "get_settings", lambda: settings)
        monkeypatch.setattr(cli, "setup_logging", lambda _log_dir: Path("unused"))
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="quorum.cli"):
            code = cli.main(list(argv))
        return code, [r.getMessage() for r in caplog.records if r.name == "quorum.cli"]

    return run


def dataset(settings: Settings) -> list[dict]:
    """One FULL packet per train company, a test packet, and a bundle repeating AAA's 10-K (a duplicate)."""
    packets = [(f"pkt_{i:04d}", "full", "train", documents_of_company(t)) for i, t in enumerate(TRAIN, 1)]
    packets.append(("pkt_0005", "full", "test", documents_of_company("EEE")))
    packets.append(("pkt_0006", "bundle", "train", documents_of_company("AAA")[:1]))
    return write_manifest(settings, packets)


def test_true_documents_labels_and_dedupe(sec_settings: Settings) -> None:
    entries = dataset(sec_settings)
    # the bundle repeats AAA's 10-K from the same filing
    entries[5]["docs"][0]["accession"] = entries[0]["docs"][0]["accession"]
    manifest_path(sec_settings).write_text("".join(json.dumps(e) + "\n" for e in entries))

    data = true_documents(sec_settings, "train")

    assert len(data.docs) == 4 * 8 and data.duplicates == 1
    assert [d.label for d in data.docs[:8]] == [
        "10-K", "10-Q", "EX-10", "EX-21", "EX-23", "EX-31", "EX-32", "EX-99"
    ]  # fmt: skip
    assert "FORM 10-K" in data.docs[0].text and "pkt_" not in data.docs[0].text


def test_train_then_eval(sec_settings: Settings, run_cli) -> None:
    dataset(sec_settings)

    code, lines = run_cli(sec_settings, "train-classifier")

    assert code == cli.EXIT_OK
    assert any(line.startswith("train-classifier: 33 documents") for line in lines)
    assert model_path(sec_settings).is_file()
    report = json.loads((sec_settings.project_root / "reports" / "classify_cv.json").read_text())
    assert report["folds"] == 4 and report["documents"] == 33
    assert {"accuracy", "macro_f1", "confusion", "per_class", "top_confusions", "review"} <= set(
        report["oof"]
    )
    assert len(report["oof"]["confusion"]["matrix"]) == 10
    assert sum(row["chosen"] for row in report["c_grid"]) == 1
    assert load_classifier(sec_settings).c == report["chosen_c"]

    code, lines = run_cli(sec_settings, "eval-classify")

    assert code == cli.EXIT_OK
    report = json.loads((sec_settings.project_root / "reports" / "classify_eval.json").read_text())
    assert report["test"]["documents"] == 8 and report["errors"] == []


def test_train_without_manifest_is_a_config_error(sec_settings: Settings, run_cli) -> None:
    code, _lines = run_cli(sec_settings, "train-classifier")
    assert code == cli.EXIT_CONFIG


def test_train_with_one_company_is_a_config_error(sec_settings: Settings, run_cli) -> None:
    write_manifest(sec_settings, [("pkt_0001", "full", "train", documents_of_company("AAA"))])
    code, _lines = run_cli(sec_settings, "train-classifier")
    assert code == cli.EXIT_CONFIG


def test_eval_without_model_is_a_config_error(sec_settings: Settings, run_cli) -> None:
    dataset(sec_settings)
    code, _lines = run_cli(sec_settings, "eval-classify")
    assert code == cli.EXIT_CONFIG


def test_eval_with_unreadable_test_packet_exits_1(sec_settings: Settings, run_cli) -> None:
    dataset(sec_settings)
    assert run_cli(sec_settings, "train-classifier")[0] == cli.EXIT_OK
    (sec_settings.paths.packets_dir / "pdf" / "pkt_0005.pdf").write_bytes(b"broken")

    code, lines = run_cli(sec_settings, "eval-classify")

    assert code == cli.EXIT_FAILURES
    report = json.loads((sec_settings.project_root / "reports" / "classify_eval.json").read_text())
    assert [e["packet_id"] for e in report["errors"]] == ["pkt_0005"]
    assert any("unreadable packets: pkt_0005" in line for line in lines)
