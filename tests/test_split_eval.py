"""Tests for quorum.eval.metrics (hand-computed cases) and quorum.eval.split_eval."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from quorum.config import Settings
from quorum.eval.metrics import BoundaryCounts, boundary_counts, exact_matches, prf
from quorum.eval.split_eval import evaluate_packets, evaluate_split, format_split_eval
from quorum.eval.train_splitter import train_splitter
from quorum.pdfutils.pages import PageFeatures
from quorum.split.base import starts_to_ranges
from split_support import full_packet, write_manifest


def test_boundary_counts_ignore_page_zero() -> None:
    counts = boundary_counts([0, 3, 5, 8], [0, 3, 6, 8, 9])
    assert (counts.tp, counts.fp, counts.fn) == (2, 2, 1)
    assert counts.errors == 3


def test_prf_hand_computed() -> None:
    precision, recall, f1 = prf(BoundaryCounts(tp=2, fp=2, fn=1))
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))  # 4/7


def test_prf_edge_cases() -> None:
    assert prf(BoundaryCounts()) == (1.0, 1.0, 1.0)  # single document, predicted as one
    assert prf(BoundaryCounts(fp=2)) == (0.0, 1.0, 0.0)  # single document cut in pieces
    assert prf(BoundaryCounts(fn=3)) == (1.0, 0.0, 0.0)  # nothing found


def test_exact_matches() -> None:
    truth = starts_to_ranges([0, 3, 5], 8)  # (0,2) (3,4) (5,7)
    pred = starts_to_ranges([0, 3, 6], 8)  # (0,2) (3,5) (6,7)
    assert exact_matches(truth, pred) == 1
    assert exact_matches(truth, truth) == 3


class FixedSplitter:
    method = "fixed"

    def __init__(self, starts: dict[int, list[int]]) -> None:
        self.starts = starts  # by page count

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        return self.starts[len(pages)]


def test_evaluate_packets_by_kind_and_worst() -> None:
    def pages(n: int) -> list[PageFeatures]:
        return [PageFeatures(index=i) for i in range(n)]

    packets = [
        ("pkt_0001", "full", [(0, 2), (3, 4), (5, 7)], pages(8)),  # predicted [0, 3, 6]: 1 tp, 1 fp, 1 fn
        ("pkt_0002", "single", [(0, 2)], pages(3)),  # predicted [0]: perfect
    ]
    splitter = FixedSplitter({8: [0, 3, 6], 3: [0]})

    methods = evaluate_packets({"fixed": splitter}, packets)

    overall = methods["fixed"]["overall"]
    assert overall["packets"] == 2
    assert overall["precision"] == 0.5 and overall["recall"] == 0.5 and overall["f1"] == 0.5
    assert overall["exact_match"] == pytest.approx(round(2 / 4, 4))  # (0,2) of pkt_0001 + the single
    assert methods["fixed"]["by_kind"]["single"]["f1"] == 1.0
    assert methods["fixed"]["by_kind"]["single"]["exact_match"] == 1.0
    assert [w["packet_id"] for w in methods["fixed"]["worst"]] == ["pkt_0001"]
    assert methods["fixed"]["worst"][0]["errors"] == 2


def test_evaluate_split_writes_the_report(sec_settings: Settings) -> None:
    write_manifest(
        sec_settings,
        [
            full_packet("pkt_0001", "train", "AAA"),
            full_packet("pkt_0002", "train", "BBB"),
            full_packet("pkt_0003", "train", "CCC"),
            full_packet("pkt_0004", "test", "TTT"),
            ("pkt_0005", "full", "test", [("UUU", [[("missing pdf", 9.0)]])]),
        ],
    )
    (sec_settings.paths.packets_dir / "pdf" / "pkt_0005.pdf").unlink()
    train_splitter(sec_settings)

    result = evaluate_split(sec_settings)

    assert result.report_path == sec_settings.project_root / "reports" / "split_eval.json"
    report = json.loads(result.report_path.read_text())
    assert report["packets"] == 1 and report["packet_errors"] == 1
    assert set(report["methods"]) == {"rules", "pairwise", "hybrid"}  # no LLM provider configured
    assert report["methods"]["rules"]["overall"]["f1"] == 1.0
    assert report["methods"]["pairwise"]["overall"]["exact_match"] == 1.0
    assert result.errors and result.errors[0].startswith("pkt_0005")
    lines = format_split_eval(result)
    assert any(line.strip().startswith("rules") for line in lines)
    assert any("worst pairwise: none" in line for line in lines)
    assert report["methods"]["hybrid"]["overall"]["f1"] == 1.0


def test_evaluate_split_without_model_uses_rules_only(sec_settings: Settings) -> None:
    write_manifest(sec_settings, [full_packet("pkt_0001", "test", "TTT")])
    result = evaluate_split(sec_settings)
    assert set(result.report["methods"]) == {"rules"}
    assert not result.errors
