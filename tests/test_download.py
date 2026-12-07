"""Tests for quorum.simulator.download. No network: index pages and documents are served by routed_get."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from conftest import RoutedGet
from quorum.config import Settings
from quorum.db.models import Company, SecFiling
from quorum.sec.client import SecClient
from quorum.sec.filing_docs import FilingDocument, document_url, index_headers_url
from quorum.sec.registry import UniverseError
from quorum.simulator.download import (
    CATALOG_FIELDS,
    EIGHTK_SCAN_LIMIT,
    NO_MAIN_DOCUMENT,
    ChosenFiling,
    base_type,
    catalog_path,
    choose_documents,
    document_filename,
    download_filing,
    has_press_release,
    run_download,
    select_filings,
)

AAA, BBB, XXX = "0000000001", "0000000002", "0000000003"

Doc = tuple[str, int | None, str]  # (type, sequence, filename)


# --------------------------------------------------------------------------- helpers


def _doc(doc_type: str, sequence: int | None, filename: str) -> FilingDocument:
    return FilingDocument(type=doc_type, sequence=sequence, filename=filename, description=None)


def _index_page(docs: Sequence[Doc]) -> bytes:
    blocks = []
    for doc_type, sequence, filename in docs:
        lines = ["&lt;DOCUMENT&gt;", f"&lt;TYPE&gt;{doc_type}"]
        if sequence is not None:
            lines.append(f"&lt;SEQUENCE&gt;{sequence}")
        lines += [f"&lt;FILENAME&gt;{filename}", "&lt;TEXT&gt;", "&lt;/DOCUMENT&gt;"]
        blocks.append("\n".join(lines))
    return ("<html><body><pre>" + "\n".join(blocks) + "</pre></body></html>").encode()


def _body(filename: str) -> bytes:
    return f"<html>{filename}</html>".encode()


def _serve(
    routed_get: RoutedGet, cik: str, accession: str, docs: Sequence[Doc], missing: Sequence[str] = ()
) -> None:
    """Serve a filing's index page and every document body except the `missing` filenames."""
    routed_get.add_bytes(index_headers_url(cik, accession), _index_page(docs))
    for _type, _seq, filename in docs:
        if filename not in missing:
            routed_get.add_bytes(document_url(cik, accession, filename), _body(filename))


def _company(session: Session, cik: str, ticker: str, sector: str | None, in_universe: bool = True) -> None:
    session.add(Company(cik=cik, ticker=ticker, name=ticker, sector=sector, in_universe=in_universe))
    session.flush()


def _filing(
    session: Session, cik: str, accession: str, form: str, filed: date, report: date | None = None
) -> None:
    session.add(
        SecFiling(
            accession=accession,
            cik=cik,
            form=form,
            filing_date=filed,
            report_date=report,
            primary_doc="x.htm",
        )
    )
    session.flush()


def _acc(cik: str, n: int) -> str:
    return f"{cik}-24-{n:06d}"


def _settings(settings: Settings, **dataset: int) -> Settings:
    return settings.model_copy(update={"dataset": settings.dataset.model_copy(update=dataset)})


def _catalog(settings: Settings) -> list[dict]:
    return [json.loads(line) for line in catalog_path(settings).read_text().splitlines()]


def _chosen(cik: str, ticker: str, accession: str, form: str = "10-K") -> ChosenFiling:
    return ChosenFiling(cik, ticker, "Tech", accession, form, date(2024, 11, 1), date(2024, 9, 28))


TENK_DOCS: list[Doc] = [
    ("10-K", 1, "aaa-10k.htm"),
    ("EX-31.1", 2, "ex311.htm"),
    ("EX-32.1", 3, "ex321.htm"),
    ("EX-101.SCH", 4, "aaa.xsd"),
    ("GRAPHIC", 5, "logo.jpg"),
]


# --------------------------------------------------------------------------- pure helpers


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("EX-31.1", "EX-31"),
        ("EX-10.2", "EX-10"),
        ("EX-99", "EX-99"),
        ("EX-99.1", "EX-99"),
        ("EX-101.INS", "EX-101"),
        ("EX-3.(I)", "EX-3"),
        ("ex-21.01 ", "EX-21"),
        ("10-K", "10-K"),
        ("GRAPHIC", "GRAPHIC"),
    ],
)
def test_base_type(raw: str, expected: str) -> None:
    assert base_type(raw) == expected


def test_choose_documents_keeps_main_and_wanted_exhibits() -> None:
    docs = [
        _doc("10-K", 1, "main.htm"),
        _doc("EX-31.1", 2, "a.htm"),
        _doc("EX-32.1", 3, "b.htm"),
        _doc("EX-99.1", 4, "c.htm"),
        _doc("EX-2.1", 5, "d.htm"),
        _doc("EX-101.SCH", 6, "e.xsd"),
        _doc("GRAPHIC", 7, "f.jpg"),
        _doc("ZIP", 8, "g.zip"),
        _doc("10-K/A", 9, "h.htm"),
    ]
    chosen = choose_documents(docs, "10-K", ["EX-31", "ex-32", "EX-99"])

    assert [(d["filename"], is_main) for d, is_main in chosen] == [
        ("main.htm", True),
        ("a.htm", False),
        ("b.htm", False),
        ("c.htm", False),
    ]


def test_has_press_release() -> None:
    assert has_press_release([_doc("8-K", 1, "a.htm"), _doc("EX-99.1", 2, "pr.htm")])
    assert not has_press_release([_doc("8-K", 1, "a.htm"), _doc("EX-99.2", 2, "b.htm")])


def test_document_filename() -> None:
    assert document_filename(1, "10-K", "a.htm") == "001_10-K_a.htm"
    assert document_filename(12, "EX-31.1", "ex311.htm") == "012_EX-31.1_ex311.htm"
    assert document_filename(None, "EX-3.(I)", "b.htm") == "000_EX-3._I__b.htm"
    assert document_filename(1234, "8-K", "c.htm") == "1234_8-K_c.htm"


# --------------------------------------------------------------------------- select_filings


def test_select_latest_periodic_filings(
    db_session: Session, sec_client: SecClient, sec_settings: Settings, routed_get: RoutedGet
) -> None:
    _company(db_session, AAA, "AAA", "Tech")
    _company(db_session, BBB, "BBB", "Banks")
    _company(db_session, XXX, "XXX", None, in_universe=False)
    for n, year in ((1, 2022), (2, 2024), (3, 2023)):
        _filing(db_session, AAA, _acc(AAA, n), "10-K", date(year, 11, 1), date(year, 9, 28))
    _filing(db_session, AAA, _acc(AAA, 4), "10-K/A", date(2025, 1, 1), date(2024, 9, 28))
    for n, month in ((5, 3), (6, 6), (7, 12)):
        _filing(db_session, AAA, _acc(AAA, n), "10-Q", date(2024, month, 20), date(2024, month, 1))
    _filing(db_session, BBB, _acc(BBB, 1), "10-K", date(2024, 2, 1), date(2023, 12, 31))
    _filing(db_session, XXX, _acc(XXX, 1), "10-K", date(2024, 2, 1), date(2023, 12, 31))

    chosen = select_filings(db_session, sec_settings, sec_client)

    assert [(c.ticker, c.form, c.accession) for c in chosen] == [
        ("AAA", "10-K", _acc(AAA, 2)),
        ("AAA", "10-K", _acc(AAA, 3)),
        ("AAA", "10-Q", _acc(AAA, 7)),
        ("AAA", "10-Q", _acc(AAA, 6)),
        ("BBB", "10-K", _acc(BBB, 1)),
    ]
    assert chosen[0] == ChosenFiling(
        AAA, "AAA", "Tech", _acc(AAA, 2), "10-K", date(2024, 11, 1), date(2024, 9, 28)
    )
    assert routed_get.calls == []  # no 8-Ks, so no SEC requests


def test_eightk_picker_skips_filings_without_press_release(
    db_session: Session, sec_client: SecClient, sec_settings: Settings, routed_get: RoutedGet
) -> None:
    _company(db_session, AAA, "AAA", "Tech")
    no_pr, broken, with_pr, older = (_acc(AAA, n) for n in (1, 2, 3, 4))
    _filing(db_session, AAA, no_pr, "8-K", date(2024, 12, 1))
    _filing(db_session, AAA, broken, "8-K", date(2024, 11, 1))  # index page 404s
    _filing(db_session, AAA, with_pr, "8-K", date(2024, 10, 1))
    _filing(db_session, AAA, older, "8-K", date(2024, 9, 1))
    _serve(routed_get, AAA, no_pr, [("8-K", 1, "a.htm"), ("EX-99.2", 2, "b.htm")])
    _serve(routed_get, AAA, with_pr, [("8-K", 1, "c.htm"), ("EX-99.1", 2, "pr.htm")])
    _serve(routed_get, AAA, older, [("8-K", 1, "d.htm"), ("EX-99.1", 2, "pr2.htm")])

    chosen = select_filings(db_session, sec_settings, sec_client)

    assert [c.accession for c in chosen] == [with_pr]
    assert routed_get.calls == [index_headers_url(AAA, a) for a in (no_pr, broken, with_pr)]


def test_eightk_picker_scans_at_most_ten(
    db_session: Session,
    sec_client: SecClient,
    sec_settings: Settings,
    routed_get: RoutedGet,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _company(db_session, AAA, "AAA", "Tech")
    for n in range(1, 13):
        accession = _acc(AAA, n)
        _filing(db_session, AAA, accession, "8-K", date(2024, 1, n))
        pr = "EX-99.1" if n <= 2 else "EX-10.1"  # only the two oldest have a press release
        _serve(routed_get, AAA, accession, [("8-K", 1, "a.htm"), (pr, 2, "b.htm")])

    assert select_filings(db_session, sec_settings, sec_client) == []
    assert len(routed_get.calls) == EIGHTK_SCAN_LIMIT
    assert "only 0 of 1 8-K with EX-99.1" in caplog.text


def test_select_only_and_unknown_ticker(
    db_session: Session, sec_client: SecClient, sec_settings: Settings
) -> None:
    _company(db_session, AAA, "AAA", "Tech")
    _company(db_session, BBB, "BBB", "Banks")
    _company(db_session, XXX, "XXX", None, in_universe=False)
    _filing(db_session, AAA, _acc(AAA, 1), "10-K", date(2024, 2, 1), date(2023, 12, 31))
    _filing(db_session, BBB, _acc(BBB, 1), "10-K", date(2024, 2, 1), date(2023, 12, 31))

    assert [c.ticker for c in select_filings(db_session, sec_settings, sec_client, only=["bbb"])] == ["BBB"]
    with pytest.raises(UniverseError, match="XXX, ZZZ"):
        select_filings(db_session, sec_settings, sec_client, only=["AAA", "ZZZ", "XXX"])


# --------------------------------------------------------------------------- download_filing


def test_download_filing_names_files_and_skips_unsupported(
    sec_client: SecClient, sec_settings: Settings, routed_get: RoutedGet, caplog: pytest.LogCaptureFixture
) -> None:
    accession = _acc(AAA, 1)
    docs: list[Doc] = [*TENK_DOCS, ("EX-99", 6, "chart.jpg"), ("EX-10.2", 7, "contract.xml")]
    _serve(routed_get, AAA, accession, docs)
    caplog.set_level("INFO")

    got = download_filing(sec_client, _chosen(AAA, "AAA", accession), sec_settings)

    filing_dir = sec_settings.paths.raw_html_dir / accession
    assert sorted(p.name for p in filing_dir.iterdir()) == [
        "001_10-K_aaa-10k.htm",
        "002_EX-31.1_ex311.htm",
        "003_EX-32.1_ex321.htm",
    ]
    assert (filing_dir / "002_EX-31.1_ex311.htm").read_bytes() == _body("ex311.htm")
    assert (got.downloaded, got.already_on_disk) == (3, 0)
    assert [(e.doc_type, e.raw_type, e.is_main) for e in got.entries] == [
        ("10-K", "10-K", True),
        ("EX-31", "EX-31.1", False),
        ("EX-32", "EX-32.1", False),
    ]
    requested = set(routed_get.calls)
    assert document_url(AAA, accession, "chart.jpg") not in requested
    assert document_url(AAA, accession, "contract.xml") not in requested
    assert "skipping EX-99 chart.jpg (unsupported file type)" in caplog.text
    assert "skipping EX-10.2 contract.xml (unsupported file type)" in caplog.text


# --------------------------------------------------------------------------- run_download


@pytest.fixture
def periodic_only(sec_settings: Settings) -> Settings:
    return _settings(sec_settings, tenk_per_company=1, tenq_per_company=0, eightk_per_company=0)


def _two_companies(session: Session, routed_get: RoutedGet) -> None:
    _company(session, AAA, "AAA", "Tech")
    _company(session, BBB, "BBB", "Banks")
    _filing(session, AAA, _acc(AAA, 1), "10-K", date(2024, 11, 1), date(2024, 9, 28))
    _filing(session, BBB, _acc(BBB, 1), "10-K", date(2024, 2, 20), date(2023, 12, 31))
    # Index order differs from sequence order on purpose: the catalog sorts by sequence.
    _serve(routed_get, AAA, _acc(AAA, 1), [TENK_DOCS[1], TENK_DOCS[0], TENK_DOCS[2]])
    _serve(routed_get, BBB, _acc(BBB, 1), [("10-K", 1, "bbb-10k.htm"), ("EX-21", 2, "subs.htm")])


def test_catalog_lines_and_rewrite(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _two_companies(db_session, routed_get)
    path = catalog_path(periodic_only)
    path.parent.mkdir(parents=True)
    path.write_text('{"ticker": "OLD", "stale": true}\n')

    result = run_download(db_session, sec_client, periodic_only)

    lines = path.read_text().splitlines()
    assert list(json.loads(lines[0])) == list(CATALOG_FIELDS)
    assert json.loads(lines[0]) == {
        "cik": AAA,
        "ticker": "AAA",
        "sector": "Tech",
        "accession": _acc(AAA, 1),
        "form": "10-K",
        "report_date": "2024-09-28",
        "sequence": 1,
        "doc_type": "10-K",
        "raw_type": "10-K",
        "filename": "aaa-10k.htm",
        "path": f"{_acc(AAA, 1)}/001_10-K_aaa-10k.htm",
        "is_main": True,
    }
    rows = _catalog(periodic_only)
    assert [(r["ticker"], r["sequence"], r["doc_type"], r["is_main"]) for r in rows] == [
        ("AAA", 1, "10-K", True),
        ("AAA", 2, "EX-31", False),
        ("AAA", 3, "EX-32", False),
        ("BBB", 1, "10-K", True),
        ("BBB", 2, "EX-21", False),
    ]
    assert all((periodic_only.paths.raw_html_dir / r["path"]).is_file() for r in rows)
    assert (result.filings, result.documents, result.downloaded, result.failures) == (2, 5, 5, [])


def test_rerun_does_not_download_files_already_on_disk(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _two_companies(db_session, routed_get)
    run_download(db_session, sec_client, periodic_only)
    first_catalog = catalog_path(periodic_only).read_text()
    shutil.rmtree(periodic_only.paths.sec_cache_dir)  # so only the on-disk check can prevent refetching
    routed_get.calls.clear()

    result = run_download(db_session, sec_client, periodic_only)

    assert routed_get.calls == [index_headers_url(AAA, _acc(AAA, 1)), index_headers_url(BBB, _acc(BBB, 1))]
    assert (result.downloaded, result.already_on_disk) == (0, 5)
    assert catalog_path(periodic_only).read_text() == first_catalog


def test_failed_filing_is_recorded_and_others_continue(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _company(db_session, AAA, "AAA", "Tech")
    _company(db_session, BBB, "BBB", "Banks")
    _filing(db_session, AAA, _acc(AAA, 1), "10-K", date(2024, 11, 1), date(2024, 9, 28))
    _filing(db_session, BBB, _acc(BBB, 1), "10-K", date(2024, 2, 20), date(2023, 12, 31))
    _serve(routed_get, AAA, _acc(AAA, 1), TENK_DOCS, missing=["ex321.htm"])
    _serve(routed_get, BBB, _acc(BBB, 1), [("10-K", 1, "bbb-10k.htm")])

    result = run_download(db_session, sec_client, periodic_only)

    assert [(f.ticker, f.accession) for f in result.failures] == [("AAA", _acc(AAA, 1))]
    assert "404" in result.failures[0].message
    assert [r["ticker"] for r in _catalog(periodic_only)] == ["BBB"]


def test_filing_without_main_document_is_skipped(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _company(db_session, AAA, "AAA", "Tech")
    accession = _acc(AAA, 1)
    _filing(db_session, AAA, accession, "10-K", date(2024, 11, 1), date(2024, 9, 28))
    _serve(routed_get, AAA, accession, [("10-K405", 1, "main.htm"), ("EX-31.1", 2, "ex311.htm")])

    result = run_download(db_session, sec_client, periodic_only)

    assert [(f.ticker, f.accession, f.message) for f in result.failures] == [
        ("AAA", accession, NO_MAIN_DOCUMENT)
    ]
    assert routed_get.calls == [index_headers_url(AAA, accession)]
    assert not (periodic_only.paths.raw_html_dir / accession).exists()
    assert _catalog(periodic_only) == []


def test_only_merges_into_existing_catalog(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _two_companies(db_session, routed_get)
    run_download(db_session, sec_client, periodic_only)
    bbb_before = [line for line in catalog_path(periodic_only).read_text().splitlines() if '"BBB"' in line]

    # BBB files a newer 10-K, and the catalog holds a stale BBB line that the merge must drop.
    _filing(db_session, BBB, _acc(BBB, 2), "10-K", date(2025, 2, 20), date(2024, 12, 31))
    _serve(routed_get, BBB, _acc(BBB, 2), [("10-K", 1, "bbb-10k-2024.htm")])
    with catalog_path(periodic_only).open("a") as fh:
        fh.write(json.dumps({**json.loads(bbb_before[0]), "accession": "stale", "sequence": 9}) + "\n")
    routed_get.calls.clear()
    aaa_before = [r for r in _catalog(periodic_only) if r["ticker"] == "AAA"]

    run_download(db_session, sec_client, periodic_only, only=["bbb"])

    rows = _catalog(periodic_only)
    assert [r for r in rows if r["ticker"] == "AAA"] == aaa_before
    assert [(r["ticker"], r["accession"], r["filename"]) for r in rows if r["ticker"] == "BBB"] == [
        ("BBB", _acc(BBB, 2), "bbb-10k-2024.htm")
    ]
    assert rows == sorted(rows, key=lambda r: (r["ticker"], r["accession"], r["sequence"]))
    assert all(AAA not in url for url in routed_get.calls)


def test_only_with_unknown_ticker_changes_nothing(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _two_companies(db_session, routed_get)
    run_download(db_session, sec_client, periodic_only)
    before = catalog_path(periodic_only).read_text()
    routed_get.calls.clear()

    with pytest.raises(UniverseError, match="NOPE"):
        run_download(db_session, sec_client, periodic_only, only=["AAA", "NOPE"])

    assert routed_get.calls == []
    assert catalog_path(periodic_only).read_text() == before


def test_only_with_corrupt_catalog_raises_before_writing(
    db_session: Session, sec_client: SecClient, periodic_only: Settings, routed_get: RoutedGet
) -> None:
    _two_companies(db_session, routed_get)
    path: Path = catalog_path(periodic_only)
    path.parent.mkdir(parents=True)
    path.write_text("not json\n")

    with pytest.raises(ValueError, match="line 1"):
        run_download(db_session, sec_client, periodic_only, only=["AAA"])

    assert path.read_text() == "not json\n"
    assert routed_get.calls == []
