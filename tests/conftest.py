"""Shared fixtures: keep tests isolated from the developer's real .env and environment."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator, Sequence
from email.message import EmailMessage
from functools import cache
from pathlib import Path

import pymupdf
import pytest
import requests
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from quorum.config import PROJECT_ROOT, Settings, get_settings
from quorum.db.session import get_engine, get_session, init_db, make_engine
from quorum.sec.client import RateLimiter, SecClient

FIXTURES = Path(__file__).parent / "fixtures"

ENV_KEYS = (
    "SEC_USER_AGENT",
    "IMAP_HOST",
    "SMTP_HOST",
    "SMTP_PORT",
    "MAIL_USER",
    "MAIL_APP_PASSWORD",
    "MAIL_TO",
    "MAIL_LABEL",
    "LLM_PROVIDER",
    "LLM_API_KEY",
    "QUORUM_PROJECT_ROOT",
)


BROWSER_SKIP_REASON = "Playwright Chromium not available (run: playwright install chromium)"


@cache
def chromium_available() -> bool:
    """True if Playwright is importable and its Chromium build is installed."""
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as playwright:
            return Path(playwright.chromium.executable_path).exists()
    except PlaywrightError:
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    browser_items = [item for item in items if "browser" in item.keywords]
    if browser_items and not chromium_available():
        for item in browser_items:
            item.add_marker(pytest.mark.skip(reason=BROWSER_SKIP_REASON))


def make_pdf(path: Path, pages: int, label: str = "page") -> Path:
    """Write a small PDF with `pages` pages, each carrying "<label> <n>"."""
    doc = pymupdf.open()
    for number in range(1, pages + 1):
        doc.new_page(width=200, height=200).insert_text((20, 40), f"{label} {number}")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


def pdf_bytes(pages: int = 2, label: str = "page", **save_options: object) -> bytes:
    """An in-memory PDF with `pages` pages; save_options go to Document.tobytes (e.g. encryption)."""
    doc = pymupdf.open()
    for number in range(1, pages + 1):
        doc.new_page(width=200, height=200).insert_text((20, 40), f"{label} {number}")
    data = doc.tobytes(**save_options)
    doc.close()
    return data


def zip_of(members: list[tuple[str, bytes]]) -> bytes:
    """A deflated zip holding the given (name, bytes) members, names written as given."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
    return buffer.getvalue()


def make_eml(
    attachments: Sequence[tuple[str, bytes, str]] = (),
    message_id: str | None = "<msg-1@test.example>",
    subject: str | None = "Documents for review",
    date: str | None = "Mon, 07 Dec 2026 10:30:00 +0000",
) -> bytes:
    """An email as bytes with (filename, bytes, mime) attachments; None leaves that header out."""
    message = EmailMessage()
    message["From"] = "sender@example.com"
    message["To"] = "inbox@example.com"
    if subject is not None:
        message["Subject"] = subject
    if date is not None:
        message["Date"] = date
    if message_id is not None:
        message["Message-ID"] = message_id
    message.set_content("Please see attached.\n")
    for name, data, mime in attachments:
        maintype, subtype = mime.split("/")
        if maintype == "text":
            message.add_attachment(data.decode("utf-8"), subtype=subtype, filename=name)
        else:
            message.add_attachment(data, maintype=maintype, subtype=subtype, filename=name)
    return message.as_bytes()


DEFAULT_SECTORS = {"Banks": ["BKA", "BKB", "BKC"], "Tech": ["TCA", "TCB", "TCC"]}


def write_rendered_dataset(settings: Settings, sectors: dict[str, list[str]] | None = None) -> list[dict]:
    """Write tiny PDFs and a rendered.jsonl for every company: a 10-K (2-page main, EX-21, EX-31.1),
    a 10-Q (main) and an 8-K (main, EX-99.1), all status ok. Returns the rows."""
    from quorum.simulator.files import doc_sort_key, write_jsonl
    from quorum.simulator.render import RENDER_VERSION, rendered_path

    filings = [
        ("10-K", 1, [("10-K", 1, 2), ("EX-21", 2, 1), ("EX-31.1", 3, 1)]),
        ("10-Q", 2, [("10-Q", 1, 1)]),
        ("8-K", 3, [("8-K", 1, 1), ("EX-99.1", 2, 1)]),
    ]
    rows = []
    cik_number = 0
    for sector, tickers in (sectors or DEFAULT_SECTORS).items():
        for ticker in tickers:
            cik_number += 1
            cik = f"{cik_number:010d}"
            for form, n, docs in filings:
                accession = f"{cik}-24-{n:06d}"
                for raw_type, seq, pages in docs:
                    relative = f"{accession}/{seq:03d}_{raw_type}.pdf"
                    make_pdf(settings.paths.pdf_dir / relative, pages, f"{ticker} {raw_type}")
                    is_main = raw_type == form
                    rows.append(
                        {
                            "cik": cik,
                            "ticker": ticker,
                            "sector": sector,
                            "accession": accession,
                            "form": form,
                            "report_date": "2024-06-30",
                            "sequence": seq,
                            "doc_type": form if is_main else raw_type.split(".")[0],
                            "raw_type": raw_type,
                            "filename": f"{raw_type.lower()}.htm",
                            "path": f"{accession}/{seq:03d}_{raw_type}_{raw_type.lower()}.htm",
                            "is_main": is_main,
                            "pdf_path": relative,
                            "page_count": pages,
                            "status": "ok",
                            "error": None,
                            "render_version": RENDER_VERSION,
                        }
                    )
    write_jsonl(rendered_path(settings), rows, sort_key=doc_sort_key)
    return rows


@pytest.fixture
def dataset_settings(sec_settings: Settings) -> Settings:
    """sec_settings with a small dataset: 1 test company per sector, 4 bundles, 3 singles."""
    dataset = sec_settings.dataset.model_copy(
        update={"test_companies_per_sector": 1, "bundle_packets": 4, "single_packets": 3}
    )
    return sec_settings.model_copy(update={"dataset": dataset})


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    get_engine.cache_clear()
    yield
    get_settings.cache_clear()
    get_engine.cache_clear()


@pytest.fixture
def sec_settings(tmp_path: Path) -> Settings:
    """Settings built in memory with every path under tmp_path; reads no .env or YAML file."""
    return Settings(
        sec_user_agent="Test User test@example.com",
        project_root=tmp_path,
        paths={
            "data_dir": "data",
            "db_path": "data/quorum.db",
            "sec_cache_dir": "data/sec_cache",
            "field_concepts": PROJECT_ROOT / "config" / "field_concepts.yaml",
        },
        sec={
            "max_requests_per_second": 5,
            "timeout_seconds": 30,
            "retries": 3,
            "cache_ttl_hours": {"registry": 168, "submissions": 24, "facts": 24},
            "keep_forms": ["10-K", "10-K/A", "10-Q", "10-Q/A", "8-K"],
        },
    )


@pytest.fixture
def db_engine(tmp_path: Path) -> Iterator[Engine]:
    engine = make_engine(tmp_path / "db" / "quorum.db")
    init_db(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    with get_session(db_engine) as session:
        yield session


class RoutedGet:
    """Stands in for requests.Session.get: serves fixture files by URL, 404 for anything else."""

    def __init__(self) -> None:
        self.routes: dict[str, bytes] = {}
        self.calls: list[str] = []

    def add(self, url: str, fixture_name: str) -> None:
        self.routes[url] = (FIXTURES / fixture_name).read_bytes()

    def add_bytes(self, url: str, body: bytes) -> None:
        self.routes[url] = body

    def __call__(self, url: str, timeout: float) -> requests.Response:
        self.calls.append(url)
        response = requests.Response()
        body = self.routes.get(url)
        response.status_code = 200 if body is not None else 404
        response._content = body or b""
        response.url = url
        return response


@pytest.fixture
def routed_get() -> RoutedGet:
    return RoutedGet()


@pytest.fixture
def sec_client(sec_settings: Settings, routed_get: RoutedGet, monkeypatch: pytest.MonkeyPatch) -> SecClient:
    """A real SecClient (cache, retries) whose network layer is routed_get; never sleeps."""
    client = SecClient(
        settings=sec_settings,
        rate_limiter=RateLimiter(1000, sleep=lambda _s: None),
        sleep=lambda _s: None,
    )
    monkeypatch.setattr(client.session, "get", routed_get)
    return client
