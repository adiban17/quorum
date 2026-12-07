"""Tests for quorum.sec.filing_docs. No network: the index-headers page comes from tests/fixtures."""

from __future__ import annotations

import pytest

from conftest import RoutedGet
from quorum.sec.client import SecClient, acc_dashed
from quorum.sec.filing_docs import (
    FilingIndexError,
    document_url,
    filing_base_url,
    index_headers_url,
    list_documents,
    parse_index_headers,
)

CIK = "0000014195"
ACCESSION = "0000014195-20-000046"


def _block(*lines: str, newline: str = "\n") -> str:
    return newline.join(
        ["&lt;DOCUMENT&gt;", *lines, "&lt;TEXT&gt;", "<a href='x'>x</a>", "&lt;/DOCUMENT&gt;"]
    )


# --------------------------------------------------------------------------- URLs


def test_acc_dashed() -> None:
    assert acc_dashed("000001419520000046") == ACCESSION
    assert acc_dashed(ACCESSION) == ACCESSION


def test_index_headers_url() -> None:
    expected = (
        "https://www.sec.gov/Archives/edgar/data/14195/000001419520000046/"
        "0000014195-20-000046-index-headers.html"
    )
    assert index_headers_url(CIK, ACCESSION) == expected
    assert index_headers_url(14195, "000001419520000046") == expected


def test_document_url() -> None:
    assert document_url(CIK, ACCESSION, "bgg-20200719.htm") == (
        "https://www.sec.gov/Archives/edgar/data/14195/000001419520000046/bgg-20200719.htm"
    )
    assert filing_base_url(CIK, ACCESSION).endswith("/14195/000001419520000046/")


@pytest.mark.parametrize("filename", ["", "  ", "../secret", "xsl/FilingSummary.xml", ".hidden"])
def test_document_url_rejects_bad_names(filename: str) -> None:
    with pytest.raises(ValueError):
        document_url(CIK, ACCESSION, filename)


# --------------------------------------------------------------------------- fixture file


@pytest.fixture
def documents(sec_client: SecClient, routed_get: RoutedGet) -> list[dict]:
    routed_get.add(index_headers_url(CIK, ACCESSION), "index_headers_sample.html")
    return list_documents(sec_client, CIK, ACCESSION)


def test_list_documents_reads_every_block(documents: list[dict], routed_get: RoutedGet) -> None:
    assert len(documents) == 298
    assert sum(d["type"] == "GRAPHIC" for d in documents) == 281
    assert routed_get.calls == [index_headers_url(CIK, ACCESSION)]


def test_list_documents_known_entries(documents: list[dict]) -> None:
    by_seq = {d["sequence"]: d for d in documents}

    assert by_seq[1] == {"type": "8-K", "sequence": 1, "filename": "bgg-20200719.htm", "description": "8-K"}
    assert by_seq[2]["type"] == "EX-2.1"
    assert by_seq[2]["filename"] == "exhibit21toform8-ksapaba.htm"
    assert by_seq[5] == {
        "type": "EX-101.SCH",
        "sequence": 5,
        "filename": "bgg-20200719.xsd",
        "description": "XBRL TAXONOMY EXTENSION SCHEMA DOCUMENT",
    }
    assert by_seq[10]["filename"] == "a31bylawamendmentjuly202001.jpg"
    assert by_seq[296]["filename"] == "FilingSummary.xml"  # not the xsl/ href in the <TEXT> part
    assert documents[-1] == {
        "type": "ZIP",
        "sequence": 300,
        "filename": "0000014195-20-000046-xbrl.zip",
        "description": "IDEA: XBRL DOCUMENT",
    }
    assert 297 not in by_seq and 298 not in by_seq  # the file really skips these sequence numbers


def test_list_documents_is_cached(
    sec_client: SecClient, routed_get: RoutedGet, documents: list[dict]
) -> None:
    assert list_documents(sec_client, CIK, ACCESSION) == documents
    assert len(routed_get.calls) == 1


# --------------------------------------------------------------------------- inline snippets


def test_crlf_and_trailing_spaces_are_stripped_and_type_upper_cased() -> None:
    page = _block(
        "&lt;TYPE&gt;ex-99.1 ",
        "&lt;SEQUENCE&gt;4 ",
        "&lt;FILENAME&gt;press.htm  ",
        "&lt;DESCRIPTION&gt;Press release ",
        newline="\r\n",
    )
    assert parse_index_headers(page) == [
        {"type": "EX-99.1", "sequence": 4, "filename": "press.htm", "description": "Press release"}
    ]


def test_missing_description_and_entities() -> None:
    page = _block("&lt;TYPE&gt;10-K", "&lt;SEQUENCE&gt;1", "&lt;FILENAME&gt;a.htm") + _block(
        "&lt;TYPE&gt;EX-21", "&lt;SEQUENCE&gt;x", "&lt;FILENAME&gt;b.htm", "&lt;DESCRIPTION&gt;Subs &amp; JVs"
    )
    docs = parse_index_headers(page)

    assert docs[0]["description"] is None
    assert docs[1]["sequence"] is None  # non-numeric
    assert docs[1]["description"] == "Subs & JVs"


def test_block_without_filename_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    page = _block("&lt;TYPE&gt;GRAPHIC", "&lt;SEQUENCE&gt;9") + _block(
        "&lt;TYPE&gt;8-K", "&lt;FILENAME&gt;a.htm"
    )

    assert [d["filename"] for d in parse_index_headers(page)] == ["a.htm"]
    assert "Skipping document block" in caplog.text


def test_page_without_documents_raises() -> None:
    with pytest.raises(FilingIndexError):
        parse_index_headers("<HTML><BODY><PRE>nothing here</PRE></BODY></HTML>")
