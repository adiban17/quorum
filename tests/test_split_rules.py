"""Tests for quorum.split.rules: start cues and vetoes."""

from __future__ import annotations

from pathlib import Path

from quorum.pdfutils.pages import PageFeatures, extract_page_features
from quorum.split.rules import RulesSplitter, is_start, page_signals
from split_support import (
    annual_filing,
    blank,
    body,
    certification,
    cover,
    exhibit,
    exhibit_index,
    packet_docs,
    press_release,
    signature,
    write_pdf,
)


def page(*lines: str, footer: int | None = None, index: int = 1) -> PageFeatures:
    text = "\n".join(lines)
    return PageFeatures(
        index=index,
        text=text,
        top_lines=list(lines[:12]),
        bottom_lines=list(lines[-3:]),
        char_count=len(text.replace(" ", "").replace("\n", "")),
        footer_page_number=footer,
    )


FILLER = "This page carries enough ordinary words to not count as blank at all."


def test_exhibit_header_is_a_start() -> None:
    for header in ("EXHIBIT 21", "Exhibit 99.1", "EXHIBIT 10.2A", "exhibit 31.1 certification"):
        signals = page_signals(page(header, FILLER))
        assert signals["exhibit_header"], header
        assert is_start(signals)


def test_exhibit_header_must_be_in_top_three_lines() -> None:
    assert not page_signals(page(FILLER, FILLER, FILLER, "EXHIBIT 21"))["exhibit_header"]


def test_exhibit_index_is_never_a_start() -> None:
    for header in ("EXHIBIT INDEX", "Index to Exhibits"):
        signals = page_signals(page(header, "Exhibit 21.1 Subsidiaries", FILLER))
        assert signals["exhibit_index"]
        assert not is_start(signals)
    assert not page_signals(page("EXHIBIT INDEX", FILLER))["exhibit_header"]


def test_cover_page() -> None:
    signals = page_signals(page("UNITED STATES", "SECURITIES AND EXCHANGE COMMISSION", "FORM 10-Q", FILLER))
    assert signals["cover_page"] and is_start(signals)
    assert not page_signals(page("SECURITIES AND EXCHANGE COMMISSION", FILLER))["cover_page"]  # no FORM


def test_cover_page_looks_at_fifteen_lines(tmp_path: Path) -> None:
    lines = [(f"line {i}", 9.0) for i in range(12)] + [
        ("SECURITIES AND EXCHANGE COMMISSION", 9.0),
        ("FORM 8-K", 9.0),
    ]
    (features,) = extract_page_features(write_pdf(tmp_path / "c.pdf", [lines]))
    assert page_signals(features)["cover_page"]


def test_certification_and_press_release() -> None:
    assert is_start(page_signals(page("CERTIFICATION PURSUANT TO 18 U.S.C. SECTION 1350", FILLER)))
    assert is_start(page_signals(page("Certification of Chief Financial Officer", FILLER)))
    assert is_start(page_signals(page("FOR IMMEDIATE RELEASE", FILLER)))
    assert is_start(page_signals(page("Acme Reports Second Quarter 2024 Results", FILLER)))
    assert not page_signals(page("Acme reports", "quarter", FILLER))["press_release"]  # not on one line


def test_page_number_reset() -> None:
    prev = page(FILLER, "14", footer=14)
    assert page_signals(page(FILLER, "1", footer=1), prev)["page_reset"]
    assert not page_signals(page(FILLER, "1", footer=1), page(FILLER, footer=None))["page_reset"]
    assert not page_signals(page(FILLER, "15", footer=15), prev)["page_reset"]
    assert not page_signals(page(FILLER, "1", footer=1))["page_reset"]


def test_blank_and_left_blank_pages_are_never_starts() -> None:
    assert not is_start(page_signals(PageFeatures(index=3)))
    assert not is_start(page_signals(page("EXHIBIT 21")))  # too little text: blank
    left_blank = page("EXHIBIT 32", "This page intentionally left blank.", FILLER)
    assert not is_start(page_signals(left_blank))


def test_signature_page_is_never_a_start() -> None:
    signals = page_signals(
        page("SIGNATURES", "CERTIFICATION OF the registrant", FILLER, footer=1), page(FILLER, footer=9)
    )
    assert signals["certification"] and signals["page_reset"] and signals["signature_page"]
    assert not is_start(signals)


def test_rules_splitter_on_a_synthetic_packet(tmp_path: Path) -> None:
    docs = annual_filing("ACME")
    pages, ranges = packet_docs(docs)
    features = extract_page_features(write_pdf(tmp_path / "p.pdf", pages))

    starts = RulesSplitter().predict_starts(features)

    assert starts == [start - 1 for start, _end in ranges]


def test_rules_splitter_individual_pages(tmp_path: Path) -> None:
    specs = [
        cover("A"),
        body("A", 2),
        exhibit_index("A"),
        exhibit("99.1", "Press", "A"),
        blank(),
        certification("A"),
        signature("A"),
        press_release("A"),
    ]
    features = extract_page_features(write_pdf(tmp_path / "p.pdf", specs))
    assert RulesSplitter().predict_starts(features) == [0, 3, 5, 7]
    assert RulesSplitter().predict_starts([]) == []
