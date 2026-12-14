"""Build a demo database for the UI.

    python -m quorum.demo.seed --db PATH [--reset] [--packets 25] [--source-db PATH]

Reference data (universe companies, their sec_filings and xbrl_facts) is copied from the real database, opened
read-only. The seed then builds its OWN packets from rendered.jsonl (status ok) into data/demo/packets/, so it
knows every page range without any ground truth: it never reads manifest.jsonl, packets.jsonl or data/packets/*.
Pipeline rows are fabricated around those real documents: every email subject starts with "[DEMO]", field
checks use the real XBRL values, and extraction boxes come from searching the real page text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import random
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import pymupdf
import yaml
from sqlalchemy import Engine, Table, create_engine, func, insert, select
from sqlalchemy.orm import Session

from quorum.config import ConfigError, Settings, get_settings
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
    SecFiling,
    StatementPage,
    XbrlFact,
)
from quorum.db.queries import DEMO_PREFIX, has_demo_data, local_day_bounds
from quorum.db.session import get_session, init_db, make_engine
from quorum.db.status import (
    Decision,
    EmailSource,
    EntityStatus,
    EventStatus,
    ExtractionMethod,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Queue,
    Statement,
)
from quorum.demo.locate import FIELD_STATEMENT, StatementHit, find_statement_pages, find_value_bbox
from quorum.logging_setup import setup_logging
from quorum.paths import resolve_data_path, to_data_rel
from quorum.simulator.files import DatasetError, Row, require_jsonl, write_atomic
from quorum.simulator.mailer import SUBJECTS
from quorum.simulator.packets import attachment_name, is_bundle_candidate, is_single_candidate, merge_pdfs
from quorum.simulator.render import RENDER_FIELDS, RENDER_OPTIONAL, STATUS_OK, rendered_path

logger = logging.getLogger("quorum.demo.seed")

DEMO_SUBDIR = "demo"
ANALYSTS_CSV = Path("config/analysts.csv")  # under settings.project_root
DEMO_SENDER = "demo-inbox@example.com"
CHUNK = 500

KIND_TENK, KIND_TENQ, KIND_BUNDLE, KIND_SINGLE = "10-K", "10-Q", "bundle", "single"
STAGES = ("ingest", "split", "classify", "extract", "reconcile", "route")
STAGE_MS: dict[str, tuple[int, int]] = {
    "ingest": (120, 450),
    "split": (700, 3200),
    "classify": (300, 1400),
    "extract": (1800, 9000),
    "reconcile": (90, 450),
    "route": (25, 90),
}
STAGES_DONE: dict[PacketStatus, int] = {
    PacketStatus.RECEIVED: 1,
    PacketStatus.SPLIT: 2,
    PacketStatus.CLASSIFIED: 3,
    PacketStatus.EXTRACTED: 4,
    PacketStatus.RECONCILED: 5,
    PacketStatus.ROUTED: 6,
}
FAILURES: dict[str, tuple[str, str]] = {
    KIND_TENQ: ("extract", "extract: no statement table found on the statement pages"),
    KIND_BUNDLE: ("split", "split: pages 4-6 have no text layer and OCR is off"),
    KIND_SINGLE: ("classify", "classify: model file models/doc_classifier.joblib not found"),
}
MISMATCH_FIELDS = ("revenue", "net_income", "total_assets")
NOT_EXTRACTED_FIELDS = ("eps_diluted", "cash_and_equivalents")
MISMATCH_FACTOR = 1.037
LOW_CONFIDENCE = 0.55
REVIEW_FILING = frozenset(
    {FilingStatus.MISMATCH, FilingStatus.PARTIAL, FilingStatus.NEEDS_REVIEW, FilingStatus.UNMATCHED_ENTITY}
)
FULL_FORMS = (KIND_TENK, KIND_TENQ)


class DemoSeedError(RuntimeError):
    """The demo database cannot be built (bad target, missing source, nothing to build from)."""


@dataclass
class DemoPlan:
    kind: str
    docs: list[Row]  # rendered.jsonl rows in packet order
    number: int = 0
    status: PacketStatus = PacketStatus.ROUTED
    failed_stage: str | None = None
    error: str | None = None


@dataclass
class SeedResult:
    companies: int = 0
    filings: int = 0
    facts: int = 0
    emails: int = 0
    attachments: int = 0
    packets: int = 0
    documents: int = 0
    statement_pages: int = 0
    extractions: int = 0
    reconciliations: int = 0
    field_checks: int = 0
    assignments: int = 0
    events: int = 0
    statuses: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- target database


def demo_dir(settings: Settings) -> Path:
    return settings.paths.data_dir / DEMO_SUBDIR


def _readonly_engine(path: Path) -> Engine:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    return create_engine("sqlite://", creator=lambda: sqlite3.connect(uri, uri=True))


def only_demo_emails(db_path: Path) -> bool:
    """True if the database has no emails table, no emails, or only "[DEMO]" emails."""
    engine = _readonly_engine(db_path)
    try:
        with engine.connect() as conn:
            tables = conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE name = 'emails'").all()
            if not tables:
                return True
            real = conn.exec_driver_sql(
                "SELECT COUNT(*) FROM emails WHERE substr(subject, 1, ?) != ?", (len(DEMO_PREFIX), DEMO_PREFIX)
            ).scalar_one()
            return real == 0
    finally:
        engine.dispose()


def prepare_target(db_path: Path, source_db: Path, reset: bool) -> bool:
    """Check (and with reset, delete) the target. Returns False when the target is the source database itself,
    whose reference data must not be copied onto itself."""
    if db_path.exists() and db_path.resolve() == source_db.resolve():
        if reset:
            raise DemoSeedError(f"--reset would delete the source database {source_db}")
        return False
    if db_path.exists():
        if not reset:
            raise DemoSeedError(f"{db_path} already exists; pass --reset to rebuild it")
        if not only_demo_emails(db_path):
            raise DemoSeedError(f"{db_path} holds emails that are not [DEMO]; refusing to delete it")
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    return True


def clear_demo_files(settings: Settings) -> None:
    for sub, pattern in (("packets", "demo_*.pdf"), ("eml", "demo_*.eml")):
        for old in (demo_dir(settings) / sub).glob(pattern):
            old.unlink()


def copy_reference_data(source: Engine, session: Session) -> tuple[int, int, int]:
    """Copy universe companies, their sec_filings and xbrl_facts. Returns the three row counts."""
    companies_t: Table = Company.__table__  # type: ignore[assignment]
    filings_t: Table = SecFiling.__table__  # type: ignore[assignment]
    facts_t: Table = XbrlFact.__table__  # type: ignore[assignment]
    with source.connect() as conn:
        companies = [dict(r._mapping) for r in conn.execute(select(companies_t).where(companies_t.c.in_universe.is_(True)))]
        ciks = [c["cik"] for c in companies]
        filings = [dict(r._mapping) for r in conn.execute(select(filings_t).where(filings_t.c.cik.in_(ciks)))]
        facts = [dict(r._mapping) for r in conn.execute(select(facts_t).where(facts_t.c.cik.in_(ciks)))]
    for table, rows in ((companies_t, companies), (filings_t, filings), (facts_t, facts)):
        for start in range(0, len(rows), CHUNK):
            session.execute(insert(table), rows[start : start + CHUNK])
    session.flush()
    return len(companies), len(filings), len(facts)


# --------------------------------------------------------------------------- planning


def load_rendered(settings: Settings, ciks: set[str]) -> list[Row]:
    rows = require_jsonl(rendered_path(settings), RENDER_FIELDS, "render", RENDER_OPTIONAL)
    return [r for r in rows if r["status"] == STATUS_OK and r["cik"] in ciks]


def composition(n: int) -> tuple[int, int, int, int]:
    """(10-K, 10-Q, bundle, single) packet counts; 25 gives 14, 3, 5, 3."""
    tenk = max(1, round(n * 0.56))
    tenq = round(n * 0.12)
    bundle = round(n * 0.2)
    single = max(0, n - tenk - tenq - bundle)
    return tenk, tenq, bundle, single


def _doc_key(row: Row) -> tuple[str, int | None]:
    return row["accession"], row["sequence"]


def full_filings(rows: Sequence[Row], form: str, rng: random.Random) -> list[list[Row]]:
    """Filings of a form (main ok, then ok exhibits by sequence), newest first per company, companies
    interleaved across sorted sectors (shuffled within a sector)."""
    by_filing: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row["form"] == form:
            by_filing[row["accession"]].append(row)
    per_company: dict[str, list[list[Row]]] = defaultdict(list)
    sector_of: dict[str, str] = {}
    for docs in by_filing.values():
        mains = [d for d in docs if d["is_main"]]
        if not mains:
            continue
        ordered = mains[:1] + sorted((d for d in docs if not d["is_main"]), key=lambda d: d["sequence"] or 0)
        per_company[ordered[0]["cik"]].append(ordered)
        sector_of[ordered[0]["cik"]] = ordered[0]["sector"] or "Unknown"
    for filings in per_company.values():
        filings.sort(key=lambda f: (f[0]["report_date"] or "", f[0]["accession"]), reverse=True)
    sectors: dict[str, list[str]] = defaultdict(list)
    for cik in sorted(per_company):
        sectors[sector_of[cik]].append(cik)
    for ciks in sectors.values():
        rng.shuffle(ciks)
    order: list[list[Row]] = []
    rounds = max((len(f) for f in per_company.values()), default=0)
    width = max((len(c) for c in sectors.values()), default=0)
    for round_no in range(rounds):
        for index in range(width):
            for sector in sorted(sectors):
                ciks = sectors[sector]
                if index < len(ciks) and round_no < len(per_company[ciks[index]]):
                    order.append(per_company[ciks[index]][round_no])
    return order


def plan_demo_packets(rows: Sequence[Row], n: int, rng: random.Random) -> list[DemoPlan]:
    """Choose the demo packets, set their statuses and number them in email order (oldest first)."""
    n_tenk, n_tenq, n_bundle, n_single = composition(n)
    used: set[tuple[str, int | None]] = set()
    tenk = [DemoPlan(KIND_TENK, docs) for docs in full_filings(rows, KIND_TENK, rng)[:n_tenk]]
    tenq = [DemoPlan(KIND_TENQ, docs) for docs in full_filings(rows, KIND_TENQ, rng)[:n_tenq]]
    for plan in tenk + tenq:
        used.update(_doc_key(d) for d in plan.docs)

    bundles: list[DemoPlan] = []
    for _ in range(n_bundle):
        by_cik: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            if is_bundle_candidate(row) and _doc_key(row) not in used:
                by_cik[row["cik"]].append(row)
        companies = sorted(by_cik)
        if len(companies) < 2:
            break
        chosen = rng.sample(companies, min(rng.choice((2, 3)), len(companies)))
        docs = [rng.choice(by_cik[cik]) for cik in chosen]
        used.update(_doc_key(d) for d in docs)
        bundles.append(DemoPlan(KIND_BUNDLE, docs))

    singles_pool = [r for r in rows if is_single_candidate(r) and _doc_key(r) not in used]
    singles = [DemoPlan(KIND_SINGLE, [row]) for row in rng.sample(singles_pool, min(n_single, len(singles_pool)))]

    for group in (tenq, bundles, singles):
        if group:
            stage, error = FAILURES[group[0].kind]
            group[0].status, group[0].failed_stage, group[0].error = PacketStatus.FAILED, stage, error
    if len(tenk) >= 2:
        tenk[-1].status = PacketStatus.EXTRACTED
    if len(bundles) >= 2:
        bundles[-1].status = PacketStatus.CLASSIFIED

    plans = tenk + tenq + bundles + singles
    rng.shuffle(plans)
    in_progress = [p for p in plans if p.status not in (PacketStatus.ROUTED, PacketStatus.FAILED)]
    plans = [p for p in plans if p not in in_progress] + in_progress  # the newest emails are still running
    for number, plan in enumerate(plans, start=1):
        plan.number = number
    return plans


def email_times(n: int, now: datetime, rng: random.Random) -> list[datetime]:
    """n ascending receive times over the last three days, up to six of them today (local calendar day)."""
    midnight, _ = local_day_bounds(now)
    today_n = min(6, n)
    end = now - timedelta(minutes=2)
    if end <= midnight:
        end = now
    today = sorted(midnight + (end - midnight) * rng.uniform(0.02, 0.98) for _ in range(today_n))
    start = now - timedelta(days=3)
    earlier = sorted(start + (midnight - start) * rng.uniform(0.0, 0.99) for _ in range(n - today_n))
    return earlier + today


# --------------------------------------------------------------------------- facts


def pick_fact(
    facts: Sequence[XbrlFact], spec: dict[str, Any], report_date: date | None, form: str
) -> tuple[str, float] | None:
    """The XBRL value for one field: concepts in priority order, the field's unit, end = report_date, and a
    ~1-year duration (10-K) or the shortest duration (10-Q); instants for balance fields."""
    if report_date is None:
        return None
    for concept in spec["concepts"]:
        candidates = [f for f in facts if f.concept == concept and f.unit == spec["unit"] and f.end == report_date]
        if spec.get("duration", True):
            candidates = [f for f in candidates if f.start is not None]
            if form == KIND_TENK:
                candidates = [f for f in candidates if 330 <= (f.end - f.start).days <= 400]  # type: ignore[operator]
            else:
                candidates.sort(key=lambda f: (f.end - f.start).days)  # type: ignore[operator]
        else:
            candidates = [f for f in candidates if f.start is None]
        if candidates:
            return concept, candidates[0].val
    return None


def load_field_specs(settings: Settings) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(settings.paths.field_concepts.read_text(encoding="utf-8")) or {}
    return dict(data.get("fields") or {})


def load_analysts(settings: Settings) -> list[dict[str, str]]:
    path = settings.project_root / ANALYSTS_CSV
    if not path.is_file():
        raise DemoSeedError(f"{path} not found")
    with path.open(encoding="utf-8", newline="") as fh:
        return [row for row in csv.DictReader(fh)]


# --------------------------------------------------------------------------- seeding


@dataclass
class _Review:
    assignment: Assignment
    document: Document
    filing_status: FilingStatus
    mismatched: dict[str, float]  # field -> SEC value


class _Seeder:
    def __init__(self, session: Session, settings: Settings, rng: random.Random, now: datetime) -> None:
        self.session = session
        self.settings = settings
        self.rng = rng
        self.now = now
        self.specs = load_field_specs(settings)
        self.analysts = load_analysts(settings)
        self.load: dict[str, int] = defaultdict(int)
        self.sectors = dict(session.execute(select(Company.cik, Company.sector)).all())
        self.reviews: list[_Review] = []
        self.mismatch: dict[int, str] = {}  # plan number -> field
        self.not_extracted: dict[int, str] = {}
        self.unmatched: tuple[int, int] | None = None  # (plan number, doc index)
        self.entity_review: tuple[int, int] | None = None
        self.low_confidence: set[tuple[int, int]] = set()

    # ---- anomalies chosen up front so they are spread over routed packets
    def choose_anomalies(self, plans: Sequence[DemoPlan]) -> None:
        routed = [p for p in plans if p.status == PacketStatus.ROUTED]
        tenk = [p for p in routed if p.kind == KIND_TENK]
        for plan, name in zip(tenk, MISMATCH_FIELDS, strict=False):
            self.mismatch[plan.number] = name
        for plan, name in zip(tenk[len(MISMATCH_FIELDS) :], NOT_EXTRACTED_FIELDS, strict=False):
            self.not_extracted[plan.number] = name
        for plan in tenk[len(MISMATCH_FIELDS) + len(NOT_EXTRACTED_FIELDS) :][:2]:
            if len(plan.docs) > 1:
                self.low_confidence.add((plan.number, len(plan.docs)))
        bundles = [p for p in routed if p.kind == KIND_BUNDLE]
        if bundles:
            self.unmatched = (bundles[0].number, 1)
        singles = [p for p in routed if p.kind == KIND_SINGLE]
        if singles:
            self.entity_review = (singles[0].number, 1)

    def rel(self, path: Path) -> str:
        return to_data_rel(path, self.settings)

    def analyst_for(self, cik: str | None) -> str:
        sector = self.sectors.get(cik) if cik else None
        pool = [a for a in self.analysts if a["role"] == "analyst" and a["sector"] == sector]
        pool = pool or [a for a in self.analysts if a["role"] == "analyst" and a["sector"] == "General"]
        if not pool:
            raise DemoSeedError(f"{ANALYSTS_CSV} has no analyst for sector {sector!r} and no General analyst")
        choice = min(pool, key=lambda a: (self.load[a["id"]], a["id"]))
        self.load[choice["id"]] += 1
        return choice["id"]

    def reviewer(self) -> str | None:
        pool = [a for a in self.analysts if a["role"] == "reviewer"]
        if not pool:
            return None
        choice = min(pool, key=lambda a: (self.load[a["id"]], a["id"]))
        self.load[choice["id"]] += 1
        return choice["id"]

    # ---- files
    def write_files(self, plan: DemoPlan, received_at: datetime, filename: str) -> tuple[bytes, list[tuple[int, int]], Path, Path]:
        data, ranges = merge_pdfs([self.settings.paths.pdf_dir / row["pdf_path"] for row in plan.docs])
        pdf_path = demo_dir(self.settings) / "packets" / f"demo_{plan.number:04d}.pdf"
        write_atomic(pdf_path, data)
        message = EmailMessage()
        message["From"] = DEMO_SENDER
        message["To"] = "quorum-inbox@example.com"
        message["Date"] = format_datetime(received_at)
        message["Message-ID"] = self.message_id(plan)
        message["Subject"] = "(see database)"
        message.set_content(f"Demo email. Attachment {filename} is stored at {self.rel(pdf_path)}.\n")
        eml_path = demo_dir(self.settings) / "eml" / f"demo_{plan.number:04d}.eml"
        write_atomic(eml_path, message.as_bytes())
        return data, ranges, pdf_path, eml_path

    def message_id(self, plan: DemoPlan) -> str:
        return f"<demo-{plan.number:04d}.{self.settings.dataset.seed}@quorum.demo>"

    # ---- one packet
    def seed_plan(self, plan: DemoPlan, received_at: datetime) -> None:
        rng = self.rng
        filename = attachment_name(rng)
        data, ranges, pdf_path, eml_path = self.write_files(plan, received_at, filename)
        email = Email(
            message_id=self.message_id(plan),
            sender=DEMO_SENDER,
            subject=f"{DEMO_PREFIX} {rng.choice(SUBJECTS)}",
            received_at=received_at,
            source=EmailSource.EML,
            raw_path=self.rel(eml_path),
        )
        attachment = Attachment(
            email=email,
            filename=filename,
            sha256=hashlib.sha256(data).hexdigest(),
            mime="application/pdf",
            size_bytes=len(data),
            path=self.rel(pdf_path),
            is_pdf=True,
            from_zip=False,
        )
        done = (
            STAGES[: STAGES.index(plan.failed_stage)]
            if plan.failed_stage is not None
            else STAGES[: STAGES_DONE[plan.status]]
        )
        packet = Packet(
            attachment=attachment,
            path=self.rel(pdf_path),
            page_count=ranges[-1][1],
            status=plan.status,
            error=plan.error,
        )
        self.session.add_all([email, attachment, packet])
        self.session.flush()  # packet.id for log lines

        moment = received_at + timedelta(seconds=rng.uniform(5, 40))
        packet.created_at = moment
        finished: dict[str, datetime] = {}
        for stage in STAGES:
            low, high = STAGE_MS[stage]
            duration = rng.randint(low, high)
            if stage in done:
                self.event(packet, stage, EventStatus.STARTED, moment, None, None)
                moment += timedelta(milliseconds=duration)
                self.event(packet, stage, EventStatus.OK, moment, duration, None)
                finished[stage] = moment
                packet.current_stage = stage
                moment += timedelta(milliseconds=rng.randint(20, 300))
                continue
            self.event(packet, stage, EventStatus.STARTED, moment, None, None)
            packet.current_stage = stage
            if stage == plan.failed_stage:
                moment += timedelta(milliseconds=duration)
                self.event(packet, stage, EventStatus.FAILED, moment, duration, plan.error)
            break
        packet.updated_at = moment

        if "split" not in done:
            logger.info("packet_id=%s: demo packet %s %s", packet.id, plan.kind, plan.status)
            return
        documents = []
        for index, (row, (start, end)) in enumerate(zip(plan.docs, ranges, strict=True), start=1):
            classified = "classify" in done
            low_conf = (plan.number, index) in self.low_confidence
            documents.append(
                Document(
                    packet=packet,
                    doc_index=index,
                    start_page=start,
                    end_page=end,
                    path=self.rel(self.settings.paths.pdf_dir / row["pdf_path"]),
                    split_method="rules",
                    doc_type=row["doc_type"] if classified else None,
                    doc_type_conf=(LOW_CONFIDENCE if low_conf else round(rng.uniform(0.86, 0.99), 3))
                    if classified
                    else None,
                    needs_review=classified and low_conf,
                )
            )
        self.session.add_all(documents)
        self.session.flush()

        for index, (row, document) in enumerate(zip(plan.docs, documents, strict=True), start=1):
            checks: list[dict[str, Any]] | None = None
            if "extract" in done and row["is_main"] and row["form"] in FULL_FORMS:
                checks = self.extract(plan, row, document, finished["extract"])
            if "reconcile" in done:
                status = self.reconcile(plan, index, row, document, checks)
                if "route" in done:
                    self.route(plan, row, document, status, checks, finished["route"])
        logger.info("packet_id=%s: demo packet %s %s", packet.id, plan.kind, plan.status)

    def event(
        self,
        packet: Packet,
        stage: str,
        status: EventStatus,
        at: datetime,
        duration_ms: int | None,
        message: str | None,
    ) -> None:
        self.session.add(
            PipelineEvent(
                packet=packet, stage=stage, status=status, message=message, duration_ms=duration_ms, created_at=at
            )
        )

    def extract(self, plan: DemoPlan, row: Row, document: Document, at: datetime) -> list[dict[str, Any]]:
        """Statement pages and rules extractions for a 10-K/10-Q main. Returns the field check inputs."""
        facts = list(
            self.session.scalars(
                select(XbrlFact).where(XbrlFact.cik == row["cik"], XbrlFact.accn == row["accession"])
            )
        )
        report_date = date.fromisoformat(row["report_date"]) if row["report_date"] else None
        checks: list[dict[str, Any]] = []
        try:
            pdf = pymupdf.open(resolve_data_path(document.path, self.settings))
        except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
            logger.warning("packet_id=%s: cannot open %s: %s", document.packet_id, document.path, exc)
            pdf = None
        try:
            hits = find_statement_pages(pdf) if pdf is not None else {}
            for statement, hit in hits.items():
                self.session.add(
                    StatementPage(document=document, statement=statement, page_no=hit.page_no, score=hit.score)
                )
            for name, spec in self.specs.items():
                fact = pick_fact(facts, spec, report_date, row["form"])
                skipped = self.not_extracted.get(plan.number) == name
                if fact is None or skipped:
                    checks.append(
                        {
                            "field": name,
                            "extracted": None,
                            "sec_value": fact[1] if fact else None,
                            "concept": fact[0] if fact else None,
                            "status": FieldCheckStatus.NOT_EXTRACTED if skipped else FieldCheckStatus.NOT_IN_SEC,
                        }
                    )
                    continue
                concept, sec_value = fact
                mismatched = self.mismatch.get(plan.number) == name
                extracted = sec_value * MISMATCH_FACTOR if mismatched else sec_value
                statement = FIELD_STATEMENT.get(name)
                pages = candidate_pages(hits, statement, pdf.page_count if pdf is not None else 0)
                located, page_no = None, (pages[0] if pages else None)
                if pdf is not None:
                    for candidate in pages:
                        located = find_value_bbox(
                            pdf[candidate - 1],
                            sec_value,
                            list(spec.get("synonyms") or []),
                            per_share="/shares" in spec["unit"],
                        )
                        if located is not None:
                            page_no = candidate
                            break
                self.session.add(
                    Extraction(
                        document=document,
                        field=name,
                        raw_text=located.raw_text if located else None,
                        value=extracted,
                        multiplier=located.multiplier if located else 1.0,
                        page_no=page_no,
                        bbox=located.bbox if located else None,
                        method=ExtractionMethod.RULES,
                        confidence=round(self.rng.uniform(0.9, 0.99) if located else self.rng.uniform(0.6, 0.8), 3),
                        created_at=at,
                    )
                )
                checks.append(
                    {
                        "field": name,
                        "extracted": extracted,
                        "sec_value": sec_value,
                        "concept": concept,
                        "status": FieldCheckStatus.MISMATCH if mismatched else FieldCheckStatus.MATCH,
                    }
                )
        finally:
            if pdf is not None:
                pdf.close()
        return checks

    def reconcile(
        self, plan: DemoPlan, index: int, row: Row, document: Document, checks: list[dict[str, Any]] | None
    ) -> FilingStatus:
        key = (plan.number, index)
        if key == self.unmatched:
            recon = Reconciliation(
                document=document,
                matched_cik=None,
                match_score=0.41,
                matched_accession=None,
                entity_status=EntityStatus.UNMATCHED,
                filing_status=FilingStatus.UNMATCHED_ENTITY,
                reason="company name on the first page not found in the universe",
            )
        elif key == self.entity_review:
            recon = Reconciliation(
                document=document,
                matched_cik=row["cik"],
                match_score=0.72,
                matched_accession=row["accession"],
                entity_status=EntityStatus.NEEDS_REVIEW,
                filing_status=FilingStatus.NEEDS_REVIEW,
                reason="two universe companies have similar names",
            )
        else:
            status = FilingStatus.NOT_APPLICABLE if checks is None else filing_status(checks)
            recon = Reconciliation(
                document=document,
                matched_cik=row["cik"],
                match_score=round(self.rng.uniform(0.93, 1.0), 3),
                matched_accession=row["accession"],
                entity_status=EntityStatus.MATCHED,
                filing_status=status,
                reason=None,
            )
            for check in checks or []:
                extracted, sec_value = check["extracted"], check["sec_value"]
                rel = (
                    (extracted - sec_value) / abs(sec_value)
                    if extracted is not None and sec_value not in (None, 0)
                    else None
                )
                recon.field_checks.append(
                    FieldCheck(
                        field=check["field"],
                        extracted_value=extracted,
                        sec_value=sec_value,
                        sec_concept=check["concept"],
                        rel_diff=rel,
                        status=check["status"],
                    )
                )
        self.session.add(recon)
        return recon.filing_status

    def route(
        self,
        plan: DemoPlan,
        row: Row,
        document: Document,
        status: FilingStatus,
        checks: list[dict[str, Any]] | None,
        at: datetime,
    ) -> None:
        review = status in REVIEW_FILING or document.needs_review
        cik = None if status == FilingStatus.UNMATCHED_ENTITY else row["cik"]
        assignment = Assignment(
            document=document,
            analyst_id=self.analyst_for(cik),
            reviewer_id=self.reviewer() if review else None,
            queue=Queue.REVIEW if review else Queue.AUTO_CLEARED,
            assigned_at=at,
        )
        self.session.add(assignment)
        if review:
            mismatched = {
                c["field"]: c["sec_value"] for c in checks or [] if c["status"] == FieldCheckStatus.MISMATCH
            }
            self.reviews.append(_Review(assignment, document, status, mismatched))

    def seed_decisions(self) -> None:
        """Decide three review items: correct a mismatch, approve a low-confidence type, reject an unmatched one."""
        picks: list[tuple[_Review, Decision, str]] = []
        mismatch = next((r for r in self.reviews if r.mismatched), None)
        if mismatch is not None:
            picks.append((mismatch, Decision.CORRECTED, "Read the prior-year column; corrected to the filed value."))
        low = next((r for r in self.reviews if r.document.needs_review), None)
        if low is not None:
            picks.append((low, Decision.APPROVED, "Checked the exhibit type."))
        unmatched = next((r for r in self.reviews if r.filing_status == FilingStatus.UNMATCHED_ENTITY), None)
        if unmatched is not None:
            picks.append((unmatched, Decision.REJECTED, "Company is not in our coverage universe."))
        for review, decision, note in picks:
            assignment = review.assignment
            decided = min(assignment.assigned_at + timedelta(minutes=self.rng.randint(5, 90)), self.now)
            assignment.decision, assignment.decided_at, assignment.note = decision, decided, note
            if decision == Decision.CORRECTED:
                for name, sec_value in review.mismatched.items():
                    previous = self.session.scalar(
                        select(Extraction)
                        .where(Extraction.document_id == review.document.id, Extraction.field == name)
                        .order_by(Extraction.id.desc())
                        .limit(1)
                    )
                    self.session.add(
                        Extraction(
                            document=review.document,
                            field=name,
                            raw_text=note,
                            value=sec_value,
                            multiplier=1.0,
                            page_no=previous.page_no if previous else None,
                            bbox=list(previous.bbox) if previous is not None and previous.bbox else None,
                            method=ExtractionMethod.HUMAN,
                            confidence=1.0,
                            created_at=decided,
                        )
                    )

    def run(self, plans: Sequence[DemoPlan]) -> None:
        self.choose_anomalies(plans)
        for plan, received_at in zip(plans, email_times(len(plans), self.now, self.rng), strict=True):
            self.seed_plan(plan, received_at)
        self.session.flush()
        self.seed_decisions()
        self.session.add(
            PipelineEvent(
                packet_id=None,
                stage="worker",
                status=EventStatus.HEARTBEAT,
                message="idle; no new emails",
                created_at=self.now - timedelta(seconds=10),
            )
        )
        self.session.flush()


def candidate_pages(hits: dict[Statement, StatementHit], statement: Statement | None, page_count: int) -> list[int]:
    """Pages to search for a field: its statement page, then the pages either side (statements can spill
    over), then the other statement pages. 1-based, no repeats, inside the document."""
    order: list[int] = []
    if statement in hits:
        page = hits[statement].page_no  # type: ignore[index]
        order += [page, page + 1, page - 1]
    order += [hit.page_no for hit in hits.values()]
    return [p for p in dict.fromkeys(order) if 1 <= p <= page_count]


def filing_status(checks: Sequence[dict[str, Any]]) -> FilingStatus:
    """MISMATCH if any field mismatches, else PARTIAL if any was not extracted or none matched, else VERIFIED."""
    statuses = [c["status"] for c in checks]
    if FieldCheckStatus.MISMATCH in statuses:
        return FilingStatus.MISMATCH
    if FieldCheckStatus.NOT_EXTRACTED in statuses or FieldCheckStatus.MATCH not in statuses:
        return FilingStatus.PARTIAL
    return FilingStatus.VERIFIED


def _count(session: Session, model: type) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def build_demo_db(
    db_path: Path,
    settings: Settings,
    *,
    reset: bool = False,
    n_packets: int = 25,
    source_db: Path | None = None,
    now: datetime | None = None,
) -> SeedResult:
    """Build the demo database at db_path. See the module docstring."""
    if n_packets < 1:
        raise DemoSeedError(f"--packets must be at least 1, got {n_packets}")
    source_db = source_db or settings.paths.db_path
    if not source_db.is_file():
        raise DemoSeedError(f"source database {source_db} not found; run: python -m quorum.cli sec-sync")
    now = now or datetime.now(UTC)
    copy = prepare_target(db_path, source_db, reset)
    if reset:
        clear_demo_files(settings)

    result = SeedResult()
    engine = make_engine(db_path)
    try:
        init_db(engine)
        with get_session(engine) as session:
            if not copy and has_demo_data(session):
                raise DemoSeedError(f"{db_path} already has demo rows")
            if copy:
                source = _readonly_engine(source_db)
                try:
                    copy_reference_data(source, session)
                finally:
                    source.dispose()
            ciks = set(session.scalars(select(Company.cik).where(Company.in_universe.is_(True))))
            if not ciks:
                raise DemoSeedError("no universe companies in the source database; run sec-sync first")
            rows = load_rendered(settings, ciks)
            if not rows:
                raise DemoSeedError("rendered.jsonl has no ok documents for the universe companies")
            rng = random.Random(f"{settings.dataset.seed}:demo")
            plans = plan_demo_packets(rows, n_packets, rng)
            _Seeder(session, settings, rng, now).run(plans)

            result.companies = _count(session, Company)
            result.filings = _count(session, SecFiling)
            result.facts = _count(session, XbrlFact)
            result.emails = _count(session, Email)
            result.attachments = _count(session, Attachment)
            result.packets = _count(session, Packet)
            result.documents = _count(session, Document)
            result.statement_pages = _count(session, StatementPage)
            result.extractions = _count(session, Extraction)
            result.reconciliations = _count(session, Reconciliation)
            result.field_checks = _count(session, FieldCheck)
            result.assignments = _count(session, Assignment)
            result.events = _count(session, PipelineEvent)
            result.statuses = {
                status.value: count
                for status, count in session.execute(
                    select(Packet.status, func.count(Packet.id)).group_by(Packet.status)
                )
            }
    finally:
        engine.dispose()
    logger.info("Demo database %s built: %s", db_path, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m quorum.demo.seed", description="Build a demo database.")
    parser.add_argument("--db", required=True, type=Path, help="demo database to create")
    parser.add_argument("--reset", action="store_true", help="delete and rebuild an existing demo database")
    parser.add_argument("--packets", type=int, default=25, help="number of demo packets (default 25)")
    parser.add_argument("--source-db", type=Path, default=None, help="real database (default settings db_path)")
    args = parser.parse_args(argv)
    try:
        settings = get_settings()
        setup_logging(settings.paths.logs_dir)
        result = build_demo_db(
            args.db, settings, reset=args.reset, n_packets=args.packets, source_db=args.source_db
        )
    except (DemoSeedError, ConfigError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    statuses = ", ".join(f"{k} {v}" for k, v in sorted(result.statuses.items()))
    print(
        f"Demo database {args.db}: {result.packets} packets ({statuses}), {result.documents} documents, "
        f"{result.extractions} extractions, {result.field_checks} field checks, "
        f"{result.assignments} assignments; {result.companies} companies, {result.facts} XBRL facts copied."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
