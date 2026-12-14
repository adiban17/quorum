"""Synthetic documents of each SEC type for the classifier tests (pages in split_support's PageSpec form)."""

from __future__ import annotations

from split_support import PageSpec, body, certification, cover, exhibit, press_release

BODY = 9.0


def sec906(company: str) -> PageSpec:
    return [
        ("CERTIFICATION PURSUANT TO 18 U.S.C. SECTION 1350", 12),
        ("AS ADOPTED PURSUANT TO SECTION 906 OF THE SARBANES-OXLEY ACT OF 2002", 10),
        (
            f"In connection with the periodic report of {company} Corporation, the undersigned certifies.",
            BODY,
        ),
    ]


def consent(company: str) -> PageSpec:
    return [
        ("CONSENT OF INDEPENDENT REGISTERED PUBLIC ACCOUNTING FIRM", 12),
        (f"We consent to the incorporation by reference of our report on {company} Corporation.", BODY),
        ("/s/ Ernst & Young LLP", BODY),
    ]


def contract(company: str) -> PageSpec:
    return [
        ("EMPLOYMENT AGREEMENT", 12),
        (f"This agreement is entered into between {company} Corporation and the Executive.", BODY),
        ("Base salary, bonus, equity awards and termination without cause are set out below.", BODY),
    ]


def documents_of_company(company: str) -> list[tuple[str, list[PageSpec], str]]:
    """(ticker, pages, SEC type) for one company's filing: a 10-K, a 10-Q, exhibits and a press release."""
    return [
        (company, [cover(company, "10-K"), body(company, 2, 1), body(company, 3, 2)], "10-K"),
        (company, [cover(company, "10-Q"), body(company, 2, 3)], "10-Q"),
        (company, [exhibit("10.1", "Employment agreement", company), contract(company)], "EX-10.1"),
        (company, [exhibit("21.1", "Subsidiaries of the registrant", company)], "EX-21.1"),
        (company, [consent(company)], "EX-23.1"),
        (company, [certification(company)], "EX-31.1"),
        (company, [sec906(company)], "EX-32.1"),
        (company, [press_release(company), body(company, 2, 6)], "EX-99.1"),
    ]
