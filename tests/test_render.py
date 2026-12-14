"""Tests for quorum.simulator.render. Browser tests use local headless Chromium; every non-file:// request
is aborted, so nothing reaches the network."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from conftest import make_pdf
from quorum.config import Settings
from quorum.sec.registry import UniverseError
from quorum.simulator import render
from quorum.simulator.download import catalog_path, write_catalog
from quorum.simulator.files import DatasetError
from quorum.simulator.render import (
    RENDER_FIELDS,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_TOO_LONG,
    pdf_relative_path,
    render_catalog,
    rendered_path,
    text_to_html,
)

ACC_A, ACC_B = "0000000001-24-000001", "0000000002-24-000001"


def _row(
    settings: Settings,
    seq: int,
    raw_type: str,
    filename: str,
    content: bytes | None = None,
    *,
    ticker: str = "AAA",
    accession: str = ACC_A,
    is_main: bool = False,
    form: str = "10-K",
) -> dict:
    """A catalog row; writes `content` to its raw path unless None (missing raw file)."""
    relative = f"{accession}/{seq:03d}_{raw_type}_{filename}"
    if content is not None:
        raw = settings.paths.raw_html_dir / relative
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(content)
    return {
        "cik": accession[:10],
        "ticker": ticker,
        "sector": "Tech",
        "accession": accession,
        "form": form,
        "report_date": "2024-09-28",
        "sequence": seq,
        "doc_type": form if is_main else raw_type.split(".")[0],
        "raw_type": raw_type,
        "filename": filename,
        "path": relative,
        "is_main": is_main,
    }


def _pdf_bytes(tmp_path: Path, pages: int, name: str) -> bytes:
    return make_pdf(tmp_path / "src" / name, pages).read_bytes()


def _rendered(settings: Settings) -> list[dict]:
    return [json.loads(line) for line in rendered_path(settings).read_text().splitlines()]


def _html(body: str) -> bytes:
    return f"<html><body>{body}</body></html>".encode()


# --------------------------------------------------------------------------- helpers


def test_text_to_html_escapes() -> None:
    page = text_to_html("a < b & c")
    assert "a &lt; b &amp; c" in page
    assert "white-space:pre-wrap" in page and "font-size:9pt" in page


def test_pdf_relative_path() -> None:
    assert pdf_relative_path({"accession": ACC_A, "sequence": 3, "raw_type": "EX-31.1"}) == (
        f"{ACC_A}/003_EX-31.1.pdf"
    )
    assert pdf_relative_path({"accession": ACC_A, "sequence": None, "raw_type": "EX-3.(I)"}) == (
        f"{ACC_A}/000_EX-3._I_.pdf"
    )


def test_missing_catalog_raises_dataset_error(sec_settings: Settings) -> None:
    with pytest.raises(DatasetError, match="--step download"):
        render_catalog(sec_settings)


# --------------------------------------------------------------------------- PDF sources (no browser)


def test_long_exhibit_skipped_but_long_main_kept(sec_settings: Settings, tmp_path: Path) -> None:
    settings = sec_settings.model_copy(
        update={"dataset": sec_settings.dataset.model_copy(update={"max_exhibit_pages": 2})}
    )
    write_catalog(
        catalog_path(settings),
        [
            _row(settings, 1, "10-K", "main.pdf", _pdf_bytes(tmp_path, 3, "a.pdf"), is_main=True),
            _row(settings, 2, "EX-10.1", "long.pdf", _pdf_bytes(tmp_path, 3, "b.pdf")),
            _row(settings, 3, "EX-21", "short.pdf", _pdf_bytes(tmp_path, 2, "c.pdf")),
        ],
    )

    result = render_catalog(settings)

    rows = _rendered(settings)
    assert [(r["sequence"], r["status"], r["page_count"]) for r in rows] == [
        (1, STATUS_OK, 3),
        (2, STATUS_TOO_LONG, 3),
        (3, STATUS_OK, 2),
    ]
    assert list(rows[0]) == list(RENDER_FIELDS)
    assert rows[0]["pdf_path"] == f"{ACC_A}/001_10-K.pdf"
    assert (settings.paths.pdf_dir / rows[0]["pdf_path"]).is_file()
    assert (result.copied, result.skipped_too_long, result.pages_opened) == (3, 1, 0)


def test_failed_row_does_not_stop_run_and_corrupt_pdf_is_redone(
    sec_settings: Settings, tmp_path: Path
) -> None:
    write_catalog(
        catalog_path(sec_settings),
        [
            _row(sec_settings, 1, "10-K", "main.pdf", _pdf_bytes(tmp_path, 1, "a.pdf"), is_main=True),
            _row(sec_settings, 2, "EX-21", "gone.pdf", None),
            _row(sec_settings, 3, "EX-23", "bad.pdf", b"not a pdf"),
        ],
    )
    render_catalog(sec_settings)
    target = sec_settings.paths.pdf_dir / f"{ACC_A}/001_10-K.pdf"
    target.write_bytes(b"truncated")

    result = render_catalog(sec_settings)

    rows = _rendered(sec_settings)
    assert [r["status"] for r in rows] == [STATUS_OK, STATUS_FAILED, STATUS_FAILED]
    assert rows[1]["error"].startswith("FileNotFoundError: raw file missing")
    assert rows[2]["error"].startswith("ValueError: not a readable PDF")
    assert rows[1]["pdf_path"] is None and rows[1]["page_count"] is None
    assert (result.copied, result.existing, result.failed) == (1, 0, 2)
    assert pymupdf.open(target).page_count == 1


def test_progress_callback(sec_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render, "PROGRESS_EVERY", 2)
    data = _pdf_bytes(tmp_path, 1, "a.pdf")
    write_catalog(
        catalog_path(sec_settings),
        [_row(sec_settings, n, "EX-21", f"d{n}.pdf", data, is_main=n == 1) for n in (1, 2, 3)],
    )
    calls: list[tuple[int, int, str]] = []

    render_catalog(sec_settings, progress=lambda i, total, _row, status: calls.append((i, total, status)))

    assert calls == [(2, 3, STATUS_OK), (3, 3, STATUS_OK)]


def test_only_merges_and_unknown_ticker_raises(sec_settings: Settings, tmp_path: Path) -> None:
    data = _pdf_bytes(tmp_path, 1, "a.pdf")
    a = _row(sec_settings, 1, "10-K", "a.pdf", data, is_main=True)
    b = _row(sec_settings, 1, "10-K", "b.pdf", data, ticker="BBB", accession=ACC_B, is_main=True)
    write_catalog(catalog_path(sec_settings), [a, b])
    render_catalog(sec_settings)
    a_line = rendered_path(sec_settings).read_text().splitlines()[0]
    # BBB gains an exhibit; a stale BBB line in rendered.jsonl must disappear.
    b_ex = _row(sec_settings, 2, "EX-21", "subs.pdf", data, ticker="BBB", accession=ACC_B)
    write_catalog(catalog_path(sec_settings), [a, b, b_ex])
    with rendered_path(sec_settings).open("a") as fh:
        fh.write(json.dumps({**_rendered(sec_settings)[1], "accession": "stale"}) + "\n")

    result = render_catalog(sec_settings, only=["bbb"])

    lines = rendered_path(sec_settings).read_text().splitlines()
    assert lines[0] == a_line
    assert [(r["ticker"], r["sequence"]) for r in _rendered(sec_settings)] == [
        ("AAA", 1),
        ("BBB", 1),
        ("BBB", 2),
    ]
    assert (result.total, result.existing, result.copied) == (2, 1, 1)

    before = rendered_path(sec_settings).read_text()
    with pytest.raises(UniverseError, match="ZZZ"):
        render_catalog(sec_settings, only=["AAA", "ZZZ"])
    assert rendered_path(sec_settings).read_text() == before


# --------------------------------------------------------------------------- real Chromium


@pytest.mark.browser
def test_html_and_txt_render_offline(sec_settings: Settings) -> None:
    write_catalog(
        catalog_path(sec_settings),
        [
            _row(
                sec_settings,
                1,
                "10-K",
                "main.htm",
                _html('<h1>Annual report</h1><img src="https://example.com/logo.png">'),
                is_main=True,
            ),
            _row(sec_settings, 2, "EX-21", "subs.txt", b"Subsidiaries <list>\nAlpha LLC\nBeta Inc\n"),
        ],
    )

    result = render_catalog(sec_settings)

    rows = _rendered(sec_settings)
    assert [r["status"] for r in rows] == [STATUS_OK, STATUS_OK]
    assert all(r["page_count"] >= 1 for r in rows)
    with pymupdf.open(sec_settings.paths.pdf_dir / rows[1]["pdf_path"]) as doc:
        assert "Subsidiaries <list>" in doc[0].get_text()
    assert result.rendered == 2
    assert result.blocked_requests >= 1  # the remote <img> was aborted
    assert result.pages_opened == 1


@pytest.mark.browser
def test_resume_reuses_pdfs_without_a_browser(sec_settings: Settings, tmp_path: Path) -> None:
    write_catalog(
        catalog_path(sec_settings),
        [
            _row(sec_settings, 1, "10-K", "main.htm", _html("<p>main</p>"), is_main=True),
            _row(sec_settings, 2, "EX-21", "subs.txt", b"subs"),
            _row(sec_settings, 3, "EX-23", "consent.pdf", _pdf_bytes(tmp_path, 1, "c.pdf")),
        ],
    )
    render_catalog(sec_settings)
    first = rendered_path(sec_settings).read_text()
    pdfs = sorted(sec_settings.paths.pdf_dir.glob("*/*.pdf"))
    mtimes = [p.stat().st_mtime_ns for p in pdfs]

    result = render_catalog(sec_settings)

    assert (result.existing, result.rendered, result.copied, result.pages_opened) == (3, 0, 0, 0)
    assert [p.stat().st_mtime_ns for p in pdfs] == mtimes
    assert rendered_path(sec_settings).read_text() == first


@pytest.mark.browser
def test_render_error_gets_a_fresh_page(sec_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    write_catalog(
        catalog_path(sec_settings),
        [
            _row(sec_settings, n, "EX-99.1", f"doc{n}.htm", _html(f"<p>doc {n}</p>"), is_main=n == 1)
            for n in (1, 2, 3)
        ],
    )
    real = render._render_page

    def flaky(page, raw_path: Path, scratch_dir: Path) -> bytes:
        if raw_path.name.endswith("doc2.htm"):
            raise RuntimeError("boom")
        return real(page, raw_path, scratch_dir)

    monkeypatch.setattr(render, "_render_page", flaky)

    result = render_catalog(sec_settings)

    rows = _rendered(sec_settings)
    assert [r["status"] for r in rows] == [STATUS_OK, STATUS_FAILED, STATUS_OK]
    assert rows[1]["error"] == "RuntimeError: boom"
    assert (result.rendered, result.failed, result.pages_opened) == (2, 1, 2)


@pytest.mark.browser
def test_page_is_recycled_every_n_documents(sec_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render, "PAGE_RECYCLE_EVERY", 2)
    write_catalog(
        catalog_path(sec_settings),
        [
            _row(sec_settings, n, "EX-21", f"s{n}.txt", f"doc {n}".encode(), is_main=n == 1)
            for n in range(1, 6)
        ],
    )

    result = render_catalog(sec_settings)

    assert result.rendered == 5
    assert result.pages_opened == 3  # docs 1-2, 3-4, 5
