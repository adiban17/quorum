"""Tests for quorum.demo.seed and quorum.demo.locate."""

from __future__ import annotations

import builtins
import io
import itertools
import os
import random
import subprocess
import sys
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import func, select

from demo_support import (
    N_PACKETS,
    NOW,
    OUTSIDER_CIK,
    TENK_VALUES,
    DemoProject,
    prepare_project,
    seed_project,
    write_statement_pdf,
)
from quorum.config import PROJECT_ROOT, PROJECT_ROOT_ENV
from quorum.db.models import (
    Assignment,
    Attachment,
    Company,
    Document,
    Email,
    Extraction,
    FieldCheck,
    Packet,
    PipelineEvent,
    Reconciliation,
    XbrlFact,
)
from quorum.db.queries import local_day_bounds
from quorum.db.session import get_session, make_engine
from quorum.db.status import (
    Decision,
    EmailSource,
    EventStatus,
    ExtractionMethod,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Statement,
)
from quorum.demo import locate, seed
from quorum.paths import resolve_data_path


def install_open_guard(monkeypatch: pytest.MonkeyPatch, opened: list[str]) -> None:
    """Fail any Python-level open of manifest.jsonl or anything under data/packets/; record every path opened."""
    real_open = io.open

    def guard(file, *args, **kwargs):
        text = os.fspath(file) if isinstance(file, str | os.PathLike) else ""
        opened.append(text)
        if text.endswith("manifest.jsonl") or f"{os.sep}data{os.sep}packets{os.sep}" in text:
            raise AssertionError(f"seed opened {text}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guard)
    monkeypatch.setattr(io, "open", guard)


@pytest.fixture
def guarded_open() -> list[str]:
    """Paths opened while the seed ran (filled by the project fixture)."""
    return []


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guarded_open: list[str]) -> DemoProject:
    """A seeded demo project; the open guard is active while the seed runs (not while its inputs are written)."""
    root = tmp_path / "project"
    settings, source_db = prepare_project(root)
    install_open_guard(monkeypatch, guarded_open)
    return seed_project(root, settings, source_db)


def _count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


# --------------------------------------------------------------------------- whole build


def test_build_counts_and_statuses(project: DemoProject, guarded_open: list[str]) -> None:
    result = project.result
    assert guarded_open  # the guard was active (rendered.jsonl, analysts.csv, ... were read through it)
    assert not any(p.endswith("manifest.jsonl") for p in guarded_open)
    assert result.packets == result.emails == result.attachments == N_PACKETS
    assert result.statuses == {"ROUTED": 11, "FAILED": 3, "EXTRACTED": 1, "CLASSIFIED": 1}
    assert (result.companies, result.filings) == (9, 27)
    assert result.facts == 9 * 2 * len(TENK_VALUES)  # the outsider's fact is not copied
    assert result.field_checks == 9 * 6  # 8 routed 10-Ks + 1 routed 10-Q, six fields each
    assert result.reconciliations == result.assignments
    assert result.statement_pages == 9 * 3


def test_rows_follow_the_plans(project: DemoProject) -> None:
    rows = seed.load_rendered(project.settings, {c for c in _universe(project)})
    plans = seed.plan_demo_packets(rows, N_PACKETS, random.Random(f"{project.settings.dataset.seed}:demo"))
    split = [p for p in plans if p.failed_stage not in ("ingest", "split")]
    routed = [p for p in plans if p.status == PacketStatus.ROUTED]
    engine = make_engine(project.demo_db)
    with get_session(engine) as db:
        assert _count(db, Document) == sum(len(p.docs) for p in split)
        assert _count(db, Reconciliation) == sum(len(p.docs) for p in routed)
        assert db.scalar(select(func.count()).select_from(Company).where(Company.cik == OUTSIDER_CIK)) == 0
        assert db.scalar(select(func.count()).select_from(XbrlFact).where(XbrlFact.cik == OUTSIDER_CIK)) == 0
    engine.dispose()


def _universe(project: DemoProject) -> list[str]:
    engine = make_engine(project.demo_db)
    with get_session(engine) as db:
        ciks = list(db.scalars(select(Company.cik)))
    engine.dispose()
    return ciks


def test_demo_rows_are_marked_and_paths_resolve(project: DemoProject) -> None:
    settings = project.settings
    engine = make_engine(project.demo_db)
    with get_session(engine) as db:
        emails = db.scalars(select(Email)).all()
        assert all(e.subject.startswith("[DEMO] ") for e in emails)
        assert {e.source for e in emails} == {EmailSource.EML}
        paths = [e.raw_path for e in emails]
        paths += db.scalars(select(Attachment.path)).all()
        paths += db.scalars(select(Packet.path)).all()
        paths += db.scalars(select(Document.path)).all()
        for rel in paths:
            assert not rel.startswith("/") and "packets/pdf" not in rel
            assert resolve_data_path(rel, settings).is_file()
        for packet in db.scalars(select(Packet)):
            with pymupdf.open(resolve_data_path(packet.path, settings)) as pdf:
                assert pdf.page_count == packet.page_count
            docs = sorted(packet.documents, key=lambda d: d.doc_index)
            if docs:
                assert docs[0].start_page == 1 and docs[-1].end_page == packet.page_count
                assert all(a.end_page + 1 == b.start_page for a, b in itertools.pairwise(docs))
    engine.dispose()


def test_extractions_reconciliations_and_routing(project: DemoProject) -> None:
    engine = make_engine(project.demo_db)
    with get_session(engine) as db:
        methods = Counter(db.scalars(select(Extraction.method)))
        assert set(methods) == {ExtractionMethod.RULES, ExtractionMethod.HUMAN}  # never LLM
        assert methods[ExtractionMethod.HUMAN] == 1
        located = db.scalars(select(Extraction).where(Extraction.bbox.is_not(None))).all()
        assert located and all(len(e.bbox) == 4 and e.page_no in (1, 2, 3) for e in located)
        revenue = [e for e in located if e.field == "revenue" and e.method == ExtractionMethod.RULES]
        assert {e.raw_text for e in revenue} == {"391,035"} and {e.multiplier for e in revenue} == {1e6}

        filing = Counter(db.scalars(select(Reconciliation.filing_status)))
        assert filing[FilingStatus.MISMATCH] == 3
        assert filing[FilingStatus.PARTIAL] == 2
        assert filing[FilingStatus.UNMATCHED_ENTITY] == 1
        assert filing[FilingStatus.NEEDS_REVIEW] == 1
        assert filing[FilingStatus.VERIFIED] >= 1
        checks = Counter(db.scalars(select(FieldCheck.status)))
        assert checks[FieldCheckStatus.MISMATCH] == 3 and checks[FieldCheckStatus.NOT_EXTRACTED] == 2
        mismatch = db.scalar(select(FieldCheck).where(FieldCheck.status == FieldCheckStatus.MISMATCH))
        assert mismatch.rel_diff == pytest.approx(seed.MISMATCH_FACTOR - 1)

        decisions = Counter(db.scalars(select(Assignment.decision)))
        assert decisions[Decision.CORRECTED] == decisions[Decision.APPROVED] == decisions[Decision.REJECTED] == 1
        analysts = set(db.scalars(select(Assignment.analyst_id)))
        assert analysts <= {f"an{n:02d}" for n in range(1, 12)}
        assert "an11" in analysts  # the unmatched document goes to the General analyst
        assert set(db.scalars(select(Assignment.reviewer_id).where(Assignment.reviewer_id.is_not(None)))) <= {
            "rv01", "rv02"
        }

        heartbeats = db.scalars(select(PipelineEvent).where(PipelineEvent.status == EventStatus.HEARTBEAT)).all()
        assert len(heartbeats) == 1 and heartbeats[0].packet_id is None
        failed = db.scalars(select(PipelineEvent).where(PipelineEvent.status == EventStatus.FAILED)).all()
        assert len(failed) == 3 and all(e.duration_ms and e.message for e in failed)
    engine.dispose()


def test_rebuild_rules(project: DemoProject) -> None:
    settings = project.settings
    with pytest.raises(seed.DemoSeedError, match="already exists"):
        seed.build_demo_db(project.demo_db, settings, n_packets=4, now=NOW)
    with pytest.raises(seed.DemoSeedError, match="source database"):
        seed.build_demo_db(project.source_db, settings, reset=True, n_packets=4, now=NOW)

    again = seed.build_demo_db(project.demo_db, settings, reset=True, n_packets=4, now=NOW)
    assert again.packets == 4
    assert len(list((settings.paths.data_dir / "demo" / "packets").glob("demo_*.pdf"))) == 4

    engine = make_engine(project.demo_db)
    with get_session(engine) as db:
        db.add(Email(message_id="<real@x>", sender="s@x", subject="Real mail", received_at=NOW,
                     source=EmailSource.IMAP, raw_path="eml/real.eml"))
    engine.dispose()
    with pytest.raises(seed.DemoSeedError, match="not \\[DEMO\\]"):
        seed.build_demo_db(project.demo_db, settings, reset=True, n_packets=4, now=NOW)


def test_missing_source_and_bad_count(tmp_path: Path, project: DemoProject) -> None:
    with pytest.raises(seed.DemoSeedError, match="not found"):
        seed.build_demo_db(tmp_path / "x.db", project.settings, source_db=tmp_path / "none.db")
    with pytest.raises(seed.DemoSeedError, match="at least 1"):
        seed.build_demo_db(tmp_path / "x.db", project.settings, n_packets=0)


def test_prepare_target(tmp_path: Path) -> None:
    source = tmp_path / "real.db"
    source.write_bytes(b"")
    assert seed.prepare_target(source, source, reset=False) is False
    assert seed.prepare_target(tmp_path / "new.db", source, reset=False) is True


def test_cli(tmp_path: Path, project: DemoProject) -> None:
    env = {**os.environ, PROJECT_ROOT_ENV: str(project.root), "PYTHONPATH": str(PROJECT_ROOT / "src")}
    target = tmp_path / "cli.db"
    command = [sys.executable, "-m", "quorum.demo.seed", "--db", str(target), "--packets", "3"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert "3 packets" in done.stdout
    again = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert again.returncode == 2 and "--reset" in again.stderr


# --------------------------------------------------------------------------- planning helpers


def test_composition() -> None:
    assert seed.composition(25) == (14, 3, 5, 3)
    assert sum(seed.composition(7)) == 7
    assert seed.composition(1)[0] == 1


def test_plan_demo_packets(project: DemoProject) -> None:
    rows = seed.load_rendered(project.settings, set(_universe(project)))
    plans = seed.plan_demo_packets(rows, N_PACKETS, random.Random(1))
    assert [p.number for p in plans] == list(range(1, len(plans) + 1))
    keys = [(d["accession"], d["sequence"]) for p in plans for d in p.docs]
    assert len(keys) == len(set(keys))  # no document twice
    for plan in plans:
        if plan.kind == seed.KIND_BUNDLE:
            assert 2 <= len(plan.docs) <= 3 and len({d["cik"] for d in plan.docs}) == len(plan.docs)
        if plan.kind in seed.FULL_FORMS:
            assert plan.docs[0]["is_main"] and len({d["accession"] for d in plan.docs}) == 1
    running = [p.status for p in plans if p.status not in (PacketStatus.ROUTED, PacketStatus.FAILED)]
    assert [p.status for p in plans[-len(running) :]] == running  # newest emails are still in the pipeline
    assert Counter(p.status for p in plans)[PacketStatus.FAILED] == 3
    sectors = [p.docs[0]["sector"] for p in plans if p.kind == seed.KIND_TENK]
    assert len(set(sectors)) == 3


def test_email_times() -> None:
    now = datetime(2026, 3, 10, 15, 30, tzinfo=UTC)
    times = seed.email_times(25, now, random.Random(3))
    assert len(times) == 25 and times == sorted(times)
    midnight, _ = local_day_bounds(now)
    assert sum(t >= midnight for t in times) == 6
    assert all(now - timedelta(days=3) <= t < now for t in times)


def _fact(concept: str, start: date | None, end: date, val: float, unit: str = "USD") -> XbrlFact:
    return XbrlFact(cik="1", taxonomy="us-gaap", concept=concept, unit=unit, start=start, end=end, val=val,
                    accn="a", filed=end)


def test_pick_fact() -> None:
    end = date(2024, 6, 30)
    facts = [
        _fact("Revenues", date(2024, 4, 1), end, 3.0),
        _fact("Revenues", date(2023, 7, 1), end, 12.0),
        _fact("Revenues", date(2023, 10, 1), end, 9.0),
        _fact("Assets", None, end, 50.0),
        _fact("Assets", None, date(2023, 6, 30), 40.0),
        _fact("Revenues", date(2023, 7, 1), end, 99.0, unit="EUR"),
    ]
    revenue = {"unit": "USD", "duration": True, "concepts": ["SalesRevenueNet", "Revenues"]}
    assets = {"unit": "USD", "duration": False, "concepts": ["Assets"]}
    assert seed.pick_fact(facts, revenue, end, "10-K") == ("Revenues", 12.0)
    assert seed.pick_fact(facts, revenue, end, "10-Q") == ("Revenues", 3.0)
    assert seed.pick_fact(facts, assets, end, "10-K") == ("Assets", 50.0)
    assert seed.pick_fact(facts, revenue, None, "10-K") is None
    assert seed.pick_fact(facts, {"unit": "USD", "duration": True, "concepts": ["X"]}, end, "10-K") is None


def test_filing_status() -> None:
    def checks(*statuses: FieldCheckStatus) -> list[dict]:
        return [{"status": s} for s in statuses]

    match, miss = FieldCheckStatus.MATCH, FieldCheckStatus.MISMATCH
    none, not_sec = FieldCheckStatus.NOT_EXTRACTED, FieldCheckStatus.NOT_IN_SEC
    assert seed.filing_status(checks(match, not_sec)) == FilingStatus.VERIFIED
    assert seed.filing_status(checks(match, miss, none)) == FilingStatus.MISMATCH
    assert seed.filing_status(checks(match, none)) == FilingStatus.PARTIAL
    assert seed.filing_status(checks(not_sec)) == FilingStatus.PARTIAL


def test_candidate_pages() -> None:
    hits = {Statement.INCOME: locate.StatementHit(5, 1.0), Statement.BALANCE: locate.StatementHit(7, 1.0)}
    assert seed.candidate_pages(hits, Statement.INCOME, 10) == [5, 6, 4, 7]
    assert seed.candidate_pages(hits, Statement.CASH_FLOW, 10) == [5, 7]
    assert seed.candidate_pages(hits, Statement.BALANCE, 7) == [7, 6, 5]
    assert seed.candidate_pages({}, Statement.INCOME, 10) == []


# --------------------------------------------------------------------------- locate


@pytest.fixture
def statement_pdf(tmp_path: Path) -> pymupdf.Document:
    path = tmp_path / "10k.pdf"
    write_statement_pdf(path, "TST")
    doc = pymupdf.open(path)
    yield doc
    doc.close()


def test_find_statement_pages(statement_pdf: pymupdf.Document) -> None:
    hits = locate.find_statement_pages(statement_pdf)
    assert {s: h.page_no for s, h in hits.items()} == {
        Statement.INCOME: 1, Statement.BALANCE: 2, Statement.CASH_FLOW: 3,
    }
    assert all(0 < h.score <= 1 for h in hits.values())


def test_statement_score_needs_heading_near_top_and_numbers() -> None:
    numbers = " ".join(f"{n},{n:03d}" for n in range(10, 30))
    assert locate.statement_score("CONSOLIDATED BALANCE SHEETS " + numbers) == {Statement.BALANCE: 20 / 60}
    assert locate.statement_score("CONSOLIDATED BALANCE SHEETS 1,000") == {}
    assert locate.statement_score("x " * 400 + "CONSOLIDATED BALANCE SHEETS " + numbers) == {}
    assert Statement.INCOME in locate.statement_score("Statements of Consolidated Income " + numbers)
    assert Statement.INCOME not in locate.statement_score("STATEMENTS OF COMPREHENSIVE INCOME " + numbers)


def test_find_value_bbox(statement_pdf: pymupdf.Document) -> None:
    page = statement_pdf[0]
    found = locate.find_value_bbox(page, 391_035e6, ["total net sales"])
    assert found is not None
    assert (found.raw_text, found.multiplier) == ("391,035", 1e6)
    label = page.search_for("Total net sales")[0]
    x0, y0, _x1, y1 = found.bbox
    assert x0 > label.x1 and abs((y0 + y1) / 2 - (label.y0 + label.y1) / 2) < 3

    eps = locate.find_value_bbox(page, 6.08, ["diluted"], per_share=True)
    assert eps is not None and eps.raw_text == "6.08" and eps.multiplier == 1.0
    assert locate.find_value_bbox(page, 123_456e6, ["total net sales"]) is None


def test_format_candidates_and_divisors() -> None:
    assert locate.unit_divisors("(In Millions)") == [1e6]
    assert locate.unit_divisors("in thousands of dollars") == [1e3]
    assert locate.unit_divisors("nothing") == [1e6, 1e3, 1.0]
    assert locate.format_candidates(-1_234e6, False, [1e6]) == [("1,234", "(1,234)", 1e6)]
    assert locate.format_candidates(-0.5, True, [1e6]) == [("0.50", "(0.50)", 1.0)]
    assert locate.format_candidates(10.0, False, [1e6, 1.0]) == [("10", "10", 1.0)]
