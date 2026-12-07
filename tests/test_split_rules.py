"""Tests for quorum.split.rules: start cues and vetoes."""

from __future__ import annotations

from pathlib import Path

import pytest

from quorum.pdfutils.pages import PageFeatures, extract_page_features
from quorum.split.rules import RulesSplitter, is_start, page_signals, parse_exhibit_label, recent_labels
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


# --------------------------------------------------------------------------- exhibit labels (round 4)


@pytest.mark.parametrize(
    ("line", "label"),
    [
        ("Exhibit 10.14.6", "10.14.6"),
        ("EXHIBIT 21", "21"),
        ("Exhibit (10-22)", "10.22"),
        ("EXHIBIT (99-1)", "99.1"),
        ("Exhibit (4-13)", "4.13"),
        ("Exhibit 10(tt)", "10(TT)"),
        ("Exhibit 4.13", "4.13"),
        ("EXHIBIT (21)", "21"),
        ("Exhibit 19.1", "19.1"),
        ("Exhibit 10.2a", "10.2A"),
        ("Exhibit 10-22", "10.22"),  # dash and dot forms normalise to the same label
        ("Exhibit 31.1 Certification", "31.1"),  # a short title after the label is fine
        ("  EXHIBIT   99.1  ", "99.1"),
    ],
)
def test_parse_exhibit_label(line: str, label: str) -> None:
    assert parse_exhibit_label([line, FILLER]) == label


@pytest.mark.parametrize(
    "lines",
    [
        ["as described in Exhibit 10.3", FILLER],  # a sentence mention
        ["EXHIBIT INDEX", FILLER],
        ["Exhibits and Financial Statement Schedules", FILLER],
        [FILLER, FILLER, FILLER, "EXHIBIT 21"],  # below the top 3 lines
        [],
    ],
)
def test_parse_exhibit_label_rejects(lines: list[str]) -> None:
    assert parse_exhibit_label(lines) is None


def test_running_header_is_not_a_start() -> None:
    first, second = page("Exhibit 10.14.6", FILLER, index=1), page("Exhibit 10.14.6", FILLER, index=2)
    signals = page_signals(second, first)

    assert signals["exhibit_header"] and signals["exhibit_label_same"]
    assert not signals["exhibit_label_changed"]
    assert not is_start(signals)
    assert RulesSplitter().predict_starts([first, second, page("Exhibit 10.14.6", FILLER, index=3)]) == [0]


def test_label_changes_are_starts() -> None:
    signals = page_signals(page("Exhibit 31.2", FILLER), page("Exhibit 31.1", FILLER))  # same family
    assert signals["exhibit_label_changed"] and not signals["exhibit_label_same"] and is_start(signals)
    after_none = page_signals(page("EXHIBIT (21)", FILLER), page("Body text", FILLER))
    assert after_none["exhibit_label_changed"] and is_start(after_none)
    assert page_signals(page("EXHIBIT 21", FILLER))["exhibit_label_changed"]  # no previous page


def test_label_lookback_skips_an_unlabelled_page() -> None:
    pages = [page("Exhibit 19", FILLER), page("Body text", FILLER), page("Exhibit 19", FILLER)]
    assert recent_labels(pages) == [None, "19", "19"]
    assert RulesSplitter().predict_starts(pages) == [0]  # the third page is not a start
    signals = page_signals(pages[2], pages[1], recent_labels(pages)[2])
    assert signals["exhibit_label_same"] and not signals["exhibit_label_changed"]
    assert page_signals(pages[2], pages[1])["exhibit_label_changed"]  # without the look-back it would be


def test_label_lookback_is_three_pages() -> None:
    pages = [
        page("Exhibit 19", FILLER),
        *(page("Body text", FILLER) for _ in range(3)),
        page("Exhibit 19", FILLER),
    ]
    assert recent_labels(pages)[4] is None
    assert RulesSplitter().predict_starts(pages) == [0, 4]


def test_same_label_from_two_companies_still_splits_on_certification(tmp_path: Path) -> None:
    def cert(company: str) -> list:
        return [
            ("Exhibit 31.1", 12.0),
            ("CERTIFICATION OF CHIEF EXECUTIVE OFFICER", 12.0),
            (f"I have reviewed this report of {company} Corporation and believe it to be accurate.", 9.0),
        ]

    pdf = write_pdf(
        tmp_path / "bundle.pdf", [cert("ALPHA"), body("ALPHA", None), cert("BETA"), body("BETA", None)]
    )
    pages = extract_page_features(pdf)

    signals = page_signals(pages[2], pages[1], recent_labels(pages)[2])
    assert signals["exhibit_label_same"] and not signals["exhibit_label_changed"]
    assert signals["certification"]
    assert RulesSplitter().predict_starts(pages) == [0, 2]


# --------------------------------------------------------------------------- round 5: label edge cases


@pytest.mark.parametrize(
    ("line", "label"),
    [
        ("Exhibit 10.3 Form of Shareholder Value Award under the 2002 Lilly Stock Plan", "10.3"),
        ("Exhibit 21 \u2014 List of Subsidiaries & Affiliates", "21"),
        ("Exhibit 21 - MERCK & CO., INC. SUBSIDIARIES", "21"),
        (
            (
                "EXHIBIT 31.1 Rule 13a-14(a) Certification of David Ricks, Chair, President, "
                "and Chief Executive Officer"
            ),
            "31.1",
        ),
        ("Exhibit 10.3 to the Credit Agreement dated as of May 1, 2024", "10.3"),  # rejected in round 4
        ("Exhibit 21: Subsidiaries", "21"),
        ("Exhibit 21\u2013Subsidiaries", "21"),
        ("Exhibit 21\u2014Subsidiaries", "21"),
        ("Exhibit 21-MERCK", "21"),
        ("Exhibit (10-22): Amendment", "10.22"),
    ],
)
def test_long_label_lines_parse(line: str, label: str) -> None:
    assert parse_exhibit_label([line, FILLER]) == label


@pytest.mark.parametrize(
    "line",
    [
        "as described in Exhibit 10.3",
        "Exhibit Index",
        "Exhibit Number",
        "Exhibit No.",
        "Exhibit No. 21",
        "Exhibit 10.3.",
        "Exhibit 10.3a1",
    ],
)
def test_label_line_rejections(line: str) -> None:
    assert parse_exhibit_label([line, FILLER]) is None


@pytest.mark.parametrize(
    "line",
    [
        "Exhibit 101",
        "Exhibit 101:",
        "Exhibit 101.INS",
        "Exhibit 104 Cover Page",
        "EXHIBIT 101.1",
        "Exhibit 104.2",
    ],
)
def test_xbrl_exhibits_give_no_label(line: str) -> None:
    assert parse_exhibit_label([line, FILLER]) is None


def test_xbrl_line_falls_through_to_a_real_label() -> None:
    assert parse_exhibit_label(["Exhibit 101: Interactive Data Files", "Exhibit 21", FILLER]) == "21"


def test_xbrl_page_is_not_a_start() -> None:
    signals = page_signals(page("Exhibit 101: Interactive Data Files", FILLER), page("Body text", FILLER))
    assert not signals["exhibit_header"] and not signals["exhibit_label_changed"]
    assert not is_start(signals)


def test_exhibit_index_page_gives_no_label() -> None:
    index = page("EXHIBIT INDEX", "Exhibit 21.1 Subsidiaries of the registrant", FILLER)
    exhibit = page("EXHIBIT 21.1", "SUBSIDIARIES", FILLER)
    assert parse_exhibit_label(index.top_lines) is None
    assert RulesSplitter().predict_starts([page("Body text", FILLER), index, exhibit]) == [0, 2]
