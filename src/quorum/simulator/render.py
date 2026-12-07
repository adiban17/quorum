"""Render downloaded filing documents to PDF, offline, with headless Chromium (Playwright sync API)."""

from __future__ import annotations

import html
import logging
import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, Route, sync_playwright

from quorum.config import Settings
from quorum.sec.registry import UniverseError
from quorum.simulator.download import CATALOG_FIELDS, catalog_path, safe_type
from quorum.simulator.files import (
    Row,
    doc_sort_key,
    merge_for_only,
    normalise_tickers,
    read_jsonl,
    require_jsonl,
    write_atomic,
    write_jsonl,
)

logger = logging.getLogger(__name__)

RENDERED_NAME = "rendered.jsonl"
# 2: the leading EDGAR SGML wrapper (<DOCUMENT>, <TYPE>, ... <TEXT>) is stripped before rendering.
RENDER_VERSION = 2
RENDER_FIELDS: tuple[str, ...] = (
    *CATALOG_FIELDS,
    "pdf_path",
    "page_count",
    "status",
    "error",
    "render_version",
)
RENDER_OPTIONAL: dict[str, Any] = {"render_version": None}  # rows written before version 2 lack it

STATUS_OK = "ok"
STATUS_TOO_LONG = "skipped_too_long"
STATUS_FAILED = "failed"

PROGRESS_EVERY = 25
PAGE_RECYCLE_EVERY = 100
GOTO_TIMEOUT_MS = 60_000
HTML_SUFFIXES = frozenset({".htm", ".html"})
PDF_OPTIONS: dict[str, Any] = {
    "format": "Letter",
    "print_background": True,
    "margin": {"top": "0.5in", "right": "0.5in", "bottom": "0.5in", "left": "0.5in"},
}
_PRE_STYLE = "white-space:pre-wrap;font-family:monospace;font-size:9pt"

ProgressFn = Callable[[int, int, Row, str], None]


class BrowserLaunchError(RuntimeError):
    """Chromium could not be started; the whole render run stops."""


@dataclass
class RenderResult:
    total: int = 0
    rendered: int = 0  # through the browser
    copied: int = 0  # source was already a PDF
    existing: int = 0  # valid PDF already on disk
    skipped_too_long: int = 0
    failed: int = 0
    blocked_requests: int = 0
    pages_opened: int = 0


# --------------------------------------------------------------------------- helpers


def rendered_path(settings: Settings) -> Path:
    return settings.paths.pdf_dir / RENDERED_NAME


def pdf_relative_path(row: Row) -> str:
    """ "<accession>/<seq:03d>_<TYPE>.pdf", relative to pdf_dir; a missing sequence becomes 000."""
    return f"{row['accession']}/{row['sequence'] or 0:03d}_{safe_type(row['raw_type'])}.pdf"


def text_to_html(text: str) -> str:
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>'
        f'<pre style="{_PRE_STYLE}">{html.escape(text)}</pre></body></html>'
    )


_BOM = b"\xef\xbb\xbf"
# <TEXT> also takes the one line break after it, so the document comes back exactly as it sat inside.
_WRAPPER_TAG = re.compile(
    rb"\s*<DOCUMENT>|\s*<TEXT>(?:\r?\n)?|\s*<(?:TYPE|SEQUENCE|FILENAME|DESCRIPTION)>[^\r\n<]*", re.IGNORECASE
)
_WRAPPER_END = re.compile(rb"</(?:TEXT|DOCUMENT)>\Z", re.IGNORECASE)


def strip_edgar_wrapper(data: bytes) -> bytes:
    """Remove the EDGAR SGML wrapper around a filing document: the leading <DOCUMENT>, <TYPE>, <SEQUENCE>,
    <FILENAME>, <DESCRIPTION> (each with its inline value) and <TEXT> tags, and the closing </TEXT> and
    </DOCUMENT> at the very end. Only those tags are removed; a file that does not start with them comes back
    unchanged. Rendered, the wrapper printed a line such as "EX-21 4 file.htm EX-21" on exhibit first
    pages."""
    body = data.removeprefix(_BOM)
    pos = 0
    while match := _WRAPPER_TAG.match(body, pos):
        pos = match.end()
    if pos == 0:
        return data
    body = body[pos:]
    while match := _WRAPPER_END.search(body.rstrip()):
        body = body.rstrip()[: match.start()]
    return body.rstrip()


def count_pages(data: bytes) -> int:
    """Page count of PDF bytes. Raises ValueError if they are not a PDF with at least one page."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages = doc.page_count
    except Exception as exc:
        raise ValueError(f"not a readable PDF: {exc}") from exc
    if pages < 1:
        raise ValueError("PDF has no pages")
    return pages


def existing_page_count(path: Path) -> int | None:
    """Page count of a valid PDF already on disk, or None if it is missing, empty or unreadable."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return count_pages(path.read_bytes())
    except ValueError:
        logger.info("Existing PDF %s is not valid; rendering it again", path)
        return None


def _render_page(page: Page, raw_path: Path, scratch_dir: Path) -> bytes:
    """Load an .htm/.html file (or wrapped .txt) into page, without its EDGAR wrapper, and print it to PDF.

    A wrapped HTML file is written stripped to scratch_dir under the same name and loaded from there."""
    raw = raw_path.read_bytes()
    data = strip_edgar_wrapper(raw)
    if raw_path.suffix.lower() in HTML_SUFFIXES:
        source = raw_path
        if data != raw:
            source = scratch_dir / raw_path.name
            source.write_bytes(data)
        page.goto(source.as_uri(), wait_until="load", timeout=GOTO_TIMEOUT_MS)
    else:
        text = data.decode("utf-8", errors="replace")
        page.set_content(text_to_html(text), wait_until="load", timeout=GOTO_TIMEOUT_MS)
    return page.pdf(**PDF_OPTIONS)


class _Browser:
    """Chromium started on first use: one context (JavaScript off, only file:// allowed) and one page,
    replaced after a failed render and every PAGE_RECYCLE_EVERY documents."""

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._scratch: tempfile.TemporaryDirectory[str] | None = None
        self._uses = 0
        self.blocked = 0
        self.pages_opened = 0

    def _route(self, route: Route) -> None:
        if route.request.url.startswith("file://"):
            route.continue_()
        else:
            self.blocked += 1
            logger.debug("Blocked request %s", route.request.url)
            route.abort()

    def _start(self) -> BrowserContext:
        try:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch()
            context = self._browser.new_context(java_script_enabled=False)
            context.route("**/*", self._route)
        except Exception as exc:
            self.close()
            raise BrowserLaunchError(
                f"Could not start Chromium ({exc}); run: playwright install chromium"
            ) from exc
        self._context = context
        return context

    def render(self, raw_path: Path) -> bytes:
        context = self._context or self._start()
        if self._page is None or self._uses >= PAGE_RECYCLE_EVERY:
            self.discard_page()
            self._page = context.new_page()
            self.pages_opened += 1
            self._uses = 0
        self._uses += 1
        if self._scratch is None:
            self._scratch = tempfile.TemporaryDirectory(prefix="quorum-render-")
        try:
            return _render_page(self._page, raw_path, Path(self._scratch.name))
        except Exception:
            self.discard_page()  # a timed-out or crashed page is never reused
            raise

    def discard_page(self) -> None:
        if self._page is not None:
            try:
                self._page.close()
            except Exception:
                logger.debug("Ignoring error while closing a page", exc_info=True)
            self._page = None

    def close(self) -> None:
        self.discard_page()
        for closer in (self._context, self._browser):
            if closer is not None:
                try:
                    closer.close()
                except Exception:
                    logger.debug("Ignoring error while closing the browser", exc_info=True)
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                logger.debug("Ignoring error while stopping Playwright", exc_info=True)
        self._playwright = self._browser = self._context = None
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None


# --------------------------------------------------------------------------- per row


def _process_row(
    row: Row, settings: Settings, browser: _Browser, result: RenderResult, previous_version: int | None
) -> Row:
    """Render (or copy) one document. A PDF already on disk is reused only if its previous rendered.jsonl
    row is at RENDER_VERSION; older or unknown renders are redone."""
    relative = pdf_relative_path(row)
    target = settings.paths.pdf_dir / relative
    pages = existing_page_count(target) if previous_version == RENDER_VERSION else None
    if pages is not None:
        result.existing += 1
    else:
        raw_path = settings.paths.raw_html_dir / row["path"]
        if not raw_path.is_file():
            raise FileNotFoundError(f"raw file missing: {raw_path}")
        suffix = raw_path.suffix.lower()
        if suffix == ".pdf":
            data = raw_path.read_bytes()
            pages = count_pages(data)
            result.copied += 1
        elif suffix in HTML_SUFFIXES or suffix == ".txt":
            data = browser.render(raw_path)
            pages = count_pages(data)
            result.rendered += 1
        else:
            raise ValueError(f"unsupported file type {suffix!r}")
        write_atomic(target, data)

    too_long = not row["is_main"] and pages > settings.dataset.max_exhibit_pages
    return {
        **row,
        "pdf_path": relative,
        "page_count": pages,
        "status": STATUS_TOO_LONG if too_long else STATUS_OK,
        "error": None,
        "render_version": RENDER_VERSION,
    }


# --------------------------------------------------------------------------- run


def render_catalog(
    settings: Settings, only: Sequence[str] | None = None, progress: ProgressFn | None = None
) -> RenderResult:
    """Render every catalog document (or just `only` tickers) to PDF and write rendered.jsonl.

    Valid PDFs already on disk are reused only if their previous rendered.jsonl row is at RENDER_VERSION.
    One failed document never stops the run; a browser that cannot start does. Without `only` rendered.jsonl
    is rewritten; with `only` those tickers' lines are replaced and every other line (and version) is kept.
    """
    catalog = require_jsonl(catalog_path(settings), CATALOG_FIELDS, "download")
    out_path = rendered_path(settings)
    rows = catalog
    if only is not None:
        wanted = normalise_tickers(only)
        unknown = sorted(wanted - {r["ticker"] for r in catalog})
        if unknown:
            raise UniverseError(f"Not in the catalog ({catalog_path(settings)}): {', '.join(unknown)}")
        rows = [r for r in catalog if r["ticker"] in wanted]
    existing_rows = read_jsonl(out_path, RENDER_FIELDS, RENDER_OPTIONAL)  # a bad file fails before any work
    previous = {r["pdf_path"]: r["render_version"] for r in existing_rows if r["pdf_path"]}

    result = RenderResult(total=len(rows))
    out: list[Row] = []
    browser = _Browser()
    try:
        for index, row in enumerate(rows, start=1):
            try:
                record = _process_row(row, settings, browser, result, previous.get(pdf_relative_path(row)))
            except BrowserLaunchError:
                raise
            except Exception as exc:  # one document must never stop the run
                logger.warning(
                    "%s %s seq %s (%s): render failed: %s",
                    row["ticker"],
                    row["accession"],
                    row["sequence"],
                    row["raw_type"],
                    exc,
                )
                logger.debug("Render failure detail", exc_info=True)
                record = {
                    **row,
                    "pdf_path": None,
                    "page_count": None,
                    "status": STATUS_FAILED,
                    "error": f"{type(exc).__name__}: {exc}",
                    "render_version": RENDER_VERSION,
                }
            if record["status"] == STATUS_FAILED:
                result.failed += 1
            elif record["status"] == STATUS_TOO_LONG:
                result.skipped_too_long += 1
            out.append(record)
            if progress is not None and (index % PROGRESS_EVERY == 0 or index == len(rows)):
                progress(index, len(rows), row, record["status"])
    finally:
        result.blocked_requests = browser.blocked
        result.pages_opened = browser.pages_opened
        browser.close()

    final = merge_for_only(existing_rows, out, only) if only is not None else out
    total = write_jsonl(out_path, final, sort_key=doc_sort_key)
    logger.info(
        "Render finished: %d documents (%d rendered, %d copied, %d existing), %d too long, %d failed, "
        "%d requests blocked; rendered.jsonl has %d lines",
        result.total,
        result.rendered,
        result.copied,
        result.existing,
        result.skipped_too_long,
        result.failed,
        result.blocked_requests,
        total,
    )
    return result
