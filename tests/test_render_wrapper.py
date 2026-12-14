"""Tests for the EDGAR wrapper fix in quorum.simulator.render: stripping, render_version and re-rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from conftest import make_pdf
from quorum.config import Settings
from quorum.eval.split_diagnose import has_edgar_line
from quorum.simulator.download import catalog_path, write_catalog
from quorum.simulator.render import RENDER_VERSION, render_catalog, rendered_path, strip_edgar_wrapper

ACC = "0000000001-24-000001"
HTML_BODY = (
    b'<html><head><title>Document</title></head><body><div style="text-align:right">EXHIBIT 21</div>'
    b"<p>SUBSIDIARIES OF ACME CORPORATION</p><p>Acme Holdings LLC (Delaware)</p></body></html>"
)
TEXT_BODY = (
    b"EXHIBIT 31.1\nCERTIFICATION OF CHIEF EXECUTIVE OFFICER\nI, Jane Doe, certify that I have reviewed it."
)


def wrapped(
    body: bytes, type_: str = "EX-21", seq: int = 4, filename: str = "acme-20250531exhibit21.htm"
) -> bytes:
    header = (
        f"<DOCUMENT>\n<TYPE>{type_}\n<SEQUENCE>{seq}\n<FILENAME>{filename}\n<DESCRIPTION>{type_}\n<TEXT>\n"
    ).encode()
    return header + body + b"\n</TEXT>\n</DOCUMENT>\n"


# --------------------------------------------------------------------------- strip_edgar_wrapper


def test_strips_html_wrapper_and_keeps_the_body() -> None:
    assert strip_edgar_wrapper(wrapped(HTML_BODY)) == HTML_BODY


def test_strips_txt_wrapper_and_keeps_the_body() -> None:
    data = wrapped(TEXT_BODY, "EX-31.1", 6, "acme-ex311.txt")
    assert strip_edgar_wrapper(data) == TEXT_BODY


def test_unwrapped_file_is_unchanged() -> None:
    for data in (HTML_BODY, TEXT_BODY, b"", b"body ending in </TEXT>\n</DOCUMENT>\n"):
        assert strip_edgar_wrapper(data) == data


def test_case_bom_crlf_and_missing_closing_tags() -> None:
    data = b"\xef\xbb\xbf<document>\r\n<type>EX-99.1\r\n<sequence>2\r\n<text>\r\n" + HTML_BODY
    assert strip_edgar_wrapper(data) == HTML_BODY


def test_wrapper_like_text_inside_the_body_is_untouched() -> None:
    body = b"<html><body><p>See <TYPE>EX-21 in the index</p></body></html>\n<p>tail</p>"
    assert strip_edgar_wrapper(wrapped(body)) == body


def test_only_leading_tags_are_removed() -> None:
    data = b"<DOCUMENT>\n<TYPE>EX-21\n<html><body><TEXT>kept</TEXT></body></html>"
    # Without <TEXT>, the line break after the last tag value stays; the later <TEXT> tags are content.
    assert strip_edgar_wrapper(data) == b"\n<html><body><TEXT>kept</TEXT></body></html>"


# --------------------------------------------------------------------------- render_version


def _row(
    settings: Settings, ticker: str, seq: int, filename: str, content: bytes, is_main: bool = False
) -> dict:
    accession = f"{ticker[0] * 10}-24-000001".replace(ticker[0], "0", 9)
    relative = f"{accession}/{seq:03d}_EX-21_{filename}"
    raw = settings.paths.raw_html_dir / relative
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(content)
    return {
        "cik": accession[:10],
        "ticker": ticker,
        "sector": "Tech",
        "accession": accession,
        "form": "10-K",
        "report_date": "2024-09-28",
        "sequence": seq,
        "doc_type": "10-K" if is_main else "EX-21",
        "raw_type": "10-K" if is_main else "EX-21",
        "filename": filename,
        "path": relative,
        "is_main": is_main,
    }


def _rendered(settings: Settings) -> list[dict]:
    return [json.loads(line) for line in rendered_path(settings).read_text().splitlines()]


def _set_versions(settings: Settings, version: int | None, ticker: str | None = None) -> None:
    rows = _rendered(settings)
    for row in rows:
        if ticker is None or row["ticker"] == ticker:
            if version is None:
                row.pop("render_version")
            else:
                row["render_version"] = version
    rendered_path(settings).write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def pdf_catalog(sec_settings: Settings, tmp_path: Path) -> Settings:
    pdf = make_pdf(tmp_path / "src" / "doc.pdf", 2).read_bytes()
    write_catalog(
        catalog_path(sec_settings),
        [_row(sec_settings, "AAA", 1, "a.pdf", pdf), _row(sec_settings, "BBB", 1, "b.pdf", pdf)],
    )
    return sec_settings


def test_rows_carry_the_render_version(pdf_catalog: Settings) -> None:
    render_catalog(pdf_catalog)
    assert {r["render_version"] for r in _rendered(pdf_catalog)} == {RENDER_VERSION} == {2}


@pytest.mark.parametrize("old_version", [None, 1])
def test_old_or_missing_version_is_rendered_again(pdf_catalog: Settings, old_version: int | None) -> None:
    first = render_catalog(pdf_catalog)
    assert (first.copied, first.existing) == (2, 0)
    again = render_catalog(pdf_catalog)  # resume: everything already at version 2
    assert (again.copied, again.existing) == (0, 2)

    _set_versions(pdf_catalog, old_version)
    redo = render_catalog(pdf_catalog)

    assert (redo.copied, redo.existing) == (2, 0)
    assert {r["render_version"] for r in _rendered(pdf_catalog)} == {2}


def test_no_rendered_jsonl_means_render_again(pdf_catalog: Settings) -> None:
    render_catalog(pdf_catalog)
    rendered_path(pdf_catalog).unlink()  # PDFs on disk, but their version is unknown
    assert render_catalog(pdf_catalog).copied == 2


def test_only_merge_keeps_other_tickers_versions(pdf_catalog: Settings) -> None:
    render_catalog(pdf_catalog)
    _set_versions(pdf_catalog, 1)

    result = render_catalog(pdf_catalog, only=["AAA"])

    assert result.copied == 1
    assert {r["ticker"]: r["render_version"] for r in _rendered(pdf_catalog)} == {"AAA": 2, "BBB": 1}


# --------------------------------------------------------------------------- browser


def _pdf_texts(path: Path) -> list[str]:
    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


@pytest.mark.browser
def test_rendered_output_has_no_edgar_line(sec_settings: Settings) -> None:
    htm = _row(sec_settings, "AAA", 4, "acme-20250531exhibit21.htm", wrapped(HTML_BODY))
    txt = _row(sec_settings, "AAA", 6, "acme-ex311.txt", wrapped(TEXT_BODY, "EX-31.1", 6, "acme-ex311.txt"))
    write_catalog(catalog_path(sec_settings), [htm, txt])

    result = render_catalog(sec_settings)

    assert result.rendered == 2 and result.failed == 0
    texts = {
        r["filename"]: _pdf_texts(sec_settings.paths.pdf_dir / r["pdf_path"]) for r in _rendered(sec_settings)
    }
    for pages in texts.values():
        assert not any(has_edgar_line(text) for text in pages)
    html_text = " ".join(texts["acme-20250531exhibit21.htm"])
    assert "SUBSIDIARIES OF ACME CORPORATION" in html_text and "EXHIBIT 21" in html_text
    assert "acme-20250531exhibit21.htm" not in html_text
    txt_text = " ".join(texts["acme-ex311.txt"])
    assert "CERTIFICATION OF CHIEF EXECUTIVE OFFICER" in txt_text and "<TYPE>" not in txt_text
    assert not list(sec_settings.paths.raw_html_dir.rglob("*.tmp"))  # stripped copies never land in raw_html


@pytest.mark.browser
def test_unstripped_wrapper_would_show_the_line(sec_settings: Settings, tmp_path: Path) -> None:
    """Guards the test above: rendering the raw wrapped file does print the EDGAR line."""
    from playwright.sync_api import sync_playwright

    raw = tmp_path / "raw.htm"
    raw.write_bytes(wrapped(HTML_BODY))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(java_script_enabled=False)
        page.goto(raw.as_uri())
        text = page.inner_text("body")
        browser.close()
    assert has_edgar_line(text)
