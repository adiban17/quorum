"""Synthetic projects for the orchestrator / worker tests: settings, SEC rows, .eml packets and stub models.

Everything lives under a tmp_path root. The classifier is a keyword stub and the splitter the real rules splitter,
so no trained model is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from conftest import make_eml
from extract_support import CIK, PageSpec, add_acme, build_pdf, tenk_pages, tenq_cover_page, text_page
from quorum.config import PROJECT_ROOT, Settings
from quorum.db.models import Base, Packet, PipelineEvent
from quorum.db.session import get_session, init_db, make_engine
from quorum.db.status import EventStatus
from quorum.pipeline.stages import PipelineModels
from quorum.split.base import Splitter
from quorum.split.rules import RulesSplitter

TENQ_ACCESSION = "0000320193-24-000081"
TENQ_REPORT_DATE = date(2024, 6, 29)


def make_settings(root: Path) -> Settings:
    """Settings with every path under root; the repo's field concepts, sector map and analysts."""
    return Settings(
        sec_user_agent="Test User test@example.com",
        project_root=root,
        paths={
            "data_dir": "data",
            "db_path": "data/quorum.db",
            "sec_cache_dir": "data/sec_cache",
            "field_concepts": PROJECT_ROOT / "config" / "field_concepts.yaml",
            "sector_map": PROJECT_ROOT / "config" / "sector_map.csv",
            "analysts_csv": PROJECT_ROOT / "config" / "analysts.csv",
        },
        sec={
            "max_requests_per_second": 5,
            "timeout_seconds": 30,
            "retries": 3,
            "cache_ttl_hours": {"registry": 168, "submissions": 24, "facts": 24},
            "keep_forms": ["10-K", "10-K/A", "10-Q", "10-Q/A", "8-K"],
        },
    )


# --------------------------------------------------------------------------- stub models


@dataclass
class KeywordClassifier:
    """Stands in for DocClassifier: picks a type from obvious words. Raises on text containing fail_on."""

    fail_on: str | None = None
    calls: int = 0
    on_call: list = field(default_factory=list)  # callbacks run after each prediction (e.g. a stop request)

    def predict(self, text: str) -> tuple[str, float]:
        self.calls += 1
        if self.fail_on is not None and self.fail_on in text:
            raise RuntimeError(f"stub classifier refuses {self.fail_on!r}")
        for callback in self.on_call:
            callback()
        upper = text.upper()
        if "CERTIFICATION" in upper:
            return "EX-31", 0.9
        if "FORM 10-K" in upper:
            return "10-K", 0.95
        if "FORM 10-Q" in upper:
            return "10-Q", 0.95
        if "FORM 8-K" in upper:
            return "8-K", 0.9
        return "OTHER", 0.5


@dataclass
class CountingSplitter:
    inner: Splitter = field(default_factory=RulesSplitter)
    calls: int = 0

    @property
    def method(self) -> str:
        return self.inner.method

    def predict_starts(self, pages: Sequence) -> list[int]:
        self.calls += 1
        return self.inner.predict_starts(pages)


def stub_models(classifier: KeywordClassifier | None = None) -> PipelineModels:
    return PipelineModels(CountingSplitter(), classifier or KeywordClassifier(), None)


# --------------------------------------------------------------------------- packets


def certification_page() -> PageSpec:
    return [
        "CERTIFICATION PURSUANT TO SECTION 302 OF THE SARBANES-OXLEY ACT OF 2002",
        "I, Jane Doe, certify that I have reviewed this annual report on Form 10-K of Acme Corporation.",
        "Based on my knowledge, this report does not contain any untrue statement of a material fact.",
    ]


def eight_k_pages() -> list[PageSpec]:
    return [
        [
            "UNITED STATES",
            "SECURITIES AND EXCHANGE COMMISSION",
            "Washington, D.C. 20549",
            "FORM 8-K",
            "CURRENT REPORT",
            "Item 2.02 Results of Operations and Financial Condition",
            "On October 31, 2024 the registrant issued a press release announcing its results.",
        ]
    ]


def tenq_pages() -> list[PageSpec]:
    """Acme's 10-Q for the quarter ended TENQ_REPORT_DATE: its cover and one page of text."""
    return [
        tenq_cover_page("ACME CORPORATION", "June 29, 2024"),
        text_page("PART I - FINANCIAL INFORMATION", "Item 1. Financial Statements (unaudited)"),
    ]


def add_tenq(project: Project) -> None:
    """Acme's 10-Q filing in sec_filings and a fourth .eml (04.eml) carrying the 10-Q packet."""
    from reconcile_support import add_filing

    with get_session(project.engine) as session:
        add_filing(session, TENQ_ACCESSION, CIK, "10-Q", TENQ_REPORT_DATE, date(2024, 8, 2))
    raw = make_eml([("Q2 pack.pdf", pdf_of(tenq_pages()), "application/pdf")], message_id="<pkt-10q@test.example>",
                   subject="Quarterly filing")
    (project.settings.paths.eml_outbox_dir / "04.eml").write_bytes(raw)


def pdf_of(pages: Sequence[PageSpec]) -> bytes:
    with build_pdf(pages) as doc:
        return doc.tobytes()


# (file name, pages) of the three packets: a 10-K; a 10-K with a certification; an 8-K.
PACKETS: tuple[tuple[str, list[PageSpec]], ...] = (
    ("scan0001.pdf", tenk_pages()),
    ("docs_2024_11_01.pdf", [*tenk_pages(), certification_page()]),
    ("Q4 pack.pdf", eight_k_pages()),
)
CORRUPT_PDF = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> garbage, not a PDF\n"


def write_emails(settings: Settings, corrupt: bool = False) -> list[Path]:
    """One .eml per packet in eml_outbox_dir (named 01.eml ...); corrupt adds a fourth with a broken PDF."""
    outbox = settings.paths.eml_outbox_dir
    outbox.mkdir(parents=True, exist_ok=True)
    attachments = [(name, pdf_of(pages)) for name, pages in PACKETS]
    if corrupt:
        attachments.append(("scan0099.pdf", CORRUPT_PDF))
    paths = []
    for n, (name, data) in enumerate(attachments, start=1):
        raw = make_eml([(name, data, "application/pdf")], message_id=f"<pkt-{n}@test.example>", subject=f"Filings {n}")
        path = outbox / f"{n:02d}.eml"
        path.write_bytes(raw)
        paths.append(path)
    return paths


@dataclass
class Project:
    settings: Settings
    engine: Engine


def make_project(root: Path, corrupt: bool = False) -> Project:
    """A tmp project: database with Acme's company, 10-K filing and XBRL facts, and the .eml packets written."""
    settings = make_settings(root)
    engine = make_engine(settings.paths.db_path)
    init_db(engine)
    with get_session(engine) as session:
        add_acme(session)
    write_emails(settings, corrupt)
    return Project(settings, engine)


# --------------------------------------------------------------------------- inspection


def table_counts(engine: Engine, skip: Sequence[str] = ("pipeline_events",)) -> dict[str, int]:
    with get_session(engine) as session:
        return {
            table.name: session.scalar(select(func.count()).select_from(table)) or 0
            for table in Base.metadata.sorted_tables
            if table.name not in skip
        }


def packets(engine: Engine) -> list[Packet]:
    with get_session(engine) as session:
        return list(session.scalars(select(Packet).order_by(Packet.id)))


def events(engine: Engine, packet_id: int | None = None, status: EventStatus | None = None) -> list[PipelineEvent]:
    with get_session(engine) as session:
        stmt = select(PipelineEvent).order_by(PipelineEvent.id)
        if packet_id is not None:
            stmt = stmt.where(PipelineEvent.packet_id == packet_id)
        if status is not None:
            stmt = stmt.where(PipelineEvent.status == status)
        return list(session.scalars(stmt))


def stage_events(engine: Engine, packet_id: int) -> list[tuple[str, str]]:
    """(stage, status) of a packet's events, STARTED events left out."""
    return [
        (e.stage, e.status.value) for e in events(engine, packet_id) if e.status != EventStatus.STARTED
    ]


def session_of(engine: Engine) -> Session:
    return Session(bind=engine, expire_on_commit=False)
