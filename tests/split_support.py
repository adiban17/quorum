"""Synthetic filing pages, packets and manifests for the splitting tests (everything under tmp_path)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from sqlalchemy import Engine, select

from quorum.config import Settings
from quorum.db.models import Attachment, Document, Email, Packet, PipelineEvent
from quorum.db.session import get_session
from quorum.db.status import EmailSource, PacketStatus
from quorum.paths import to_data_rel
from quorum.simulator.files import write_jsonl
from quorum.simulator.packets import manifest_path, splits_path
from quorum.simulator.render import RENDER_VERSION

Line = tuple[str, float] | tuple[str, float, float]  # (text, font size[, baseline y])
PageSpec = list[Line]

BODY_SIZE = 9.0
FOOTER_Y = 775.0  # baseline inside the bottom 10% of a 792pt page
FILLER = (
    "Revenue increased compared with the prior year as a result of higher volumes and pricing.",
    "Operating expenses were managed carefully and margins improved across most segments.",
    "Liquidity remained strong with cash flows from operations funding capital expenditures.",
    "The Company is subject to risks described in the section entitled Risk Factors above.",
)


def _body(company: str, seed: int, lines: int = 6) -> list[Line]:
    return [(f"{FILLER[(seed + i) % len(FILLER)]} {company} {seed * 7 + i}", BODY_SIZE) for i in range(lines)]


def footer(text: str | int) -> Line:
    """A footer line printed at the bottom of the page."""
    return (str(text), BODY_SIZE, FOOTER_Y)


def cover(company: str, form: str = "10-K") -> PageSpec:
    return [
        ("UNITED STATES", 12),
        ("SECURITIES AND EXCHANGE COMMISSION", 12),
        ("Washington, D.C. 20549", 10),
        (f"FORM {form}", 20),
        (f"{company} Corporation", 14),
        ("Commission file number 001-12345", BODY_SIZE),
    ]


def body(company: str, page_number: int | None, seed: int = 0) -> PageSpec:
    page: PageSpec = [(f"{company} Corporation annual report", BODY_SIZE), *_body(company, seed)]
    if page_number is not None:
        page.append(footer(page_number))
    return page


def exhibit(number: str, title: str, company: str, page_number: int | None = 1) -> PageSpec:
    page: PageSpec = [(f"EXHIBIT {number}", 14), (title.upper(), 12), *_body(company, 3)]
    if page_number is not None:
        page.append(footer(f"Page {page_number}"))
    return page


def certification(company: str) -> PageSpec:
    return [
        ("CERTIFICATION OF CHIEF EXECUTIVE OFFICER", 12),
        ("PURSUANT TO SECTION 302 OF THE SARBANES-OXLEY ACT OF 2002", 10),
        (f"I have reviewed this report of {company} Corporation and believe it to be accurate.", BODY_SIZE),
        *_body(company, 5, 3),
    ]


def press_release(company: str) -> PageSpec:
    return [
        ("FOR IMMEDIATE RELEASE", 12),
        (f"{company} Reports Fourth Quarter Results", 16),
        *_body(company, 7),
    ]


def exhibit_index(company: str) -> PageSpec:
    return [
        ("EXHIBIT INDEX", 12),
        ("Exhibit 21.1 Subsidiaries of the registrant", BODY_SIZE),
        ("Exhibit 31.1 Certification of the chief executive officer", BODY_SIZE),
        *_body(company, 2, 2),
    ]


def signature(company: str, page_number: int | None = None) -> PageSpec:
    page: PageSpec = [
        ("SIGNATURES", 12),
        (
            "Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant has",
            BODY_SIZE,
        ),
        (f"duly caused this report to be signed by {company} Corporation.", BODY_SIZE),
    ]
    if page_number is not None:
        page.append(footer(page_number))
    return page


def blank() -> PageSpec:
    return []


def write_pdf(path: Path, pages: Sequence[PageSpec]) -> Path:
    doc = pymupdf.open()
    for spec in pages:
        page = doc.new_page(width=612, height=792)
        y = 50.0
        for line in spec:
            text, size = line[0], line[1]
            if len(line) == 3:
                page.insert_text((50, line[2]), text, fontsize=size)
                continue
            y += size + 6
            page.insert_text((50, y), text, fontsize=size)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


def annual_filing(company: str) -> list[list[PageSpec]]:
    """A 10-K main (cover, 3 body pages, signatures, exhibit index), EX-21, EX-31 and a press release."""
    return [
        [
            cover(company),
            body(company, 2, 1),
            body(company, 3, 2),
            body(company, 4, 3),
            signature(company, 5),
            exhibit_index(company),
        ],
        [exhibit("21.1", "Subsidiaries of the registrant", company)],
        [certification(company), body(company, None, 4)],
        [press_release(company), body(company, 2, 6)],
    ]


def packet_docs(docs: Sequence[Sequence[PageSpec]]) -> tuple[list[PageSpec], list[tuple[int, int]]]:
    """Flatten documents into pages and their 1-based (start, end) ranges."""
    pages: list[PageSpec] = []
    ranges: list[tuple[int, int]] = []
    for doc in docs:
        start = len(pages) + 1
        pages.extend(doc)
        ranges.append((start, len(pages)))
    return pages, ranges


def write_manifest(
    settings: Settings,
    packets: Sequence[tuple[str, str, str, list]],
    sectors: dict[str, str] | None = None,
) -> list[dict]:
    """packets = (packet_id, kind, split, [(ticker, pages of one doc[, SEC type]), ...]).

    Writes the packet PDFs, manifest.jsonl and splits.jsonl (sector from sectors, default "Tech"). The SEC
    type defaults to "X"; each packet gets its own accession."""
    entries = []
    company_split: dict[str, str] = {}
    for number, (packet_id, kind, split, raw_docs) in enumerate(packets, start=1):
        docs = [(d[0], d[1]) for d in raw_docs]
        raw_types = [d[2] if len(d) > 2 else "X" for d in raw_docs]
        pages, ranges = packet_docs([doc for _ticker, doc in docs])
        relative = f"pdf/{packet_id}.pdf"
        path = write_pdf(settings.paths.packets_dir / relative, pages)
        company_split.update({ticker: split for ticker, _doc in docs})
        data = path.read_bytes()
        entries.append(
            {
                "packet_id": packet_id,
                "file": relative,
                "attachment_name": "scan0001.pdf",
                "sha256": hashlib.sha256(data).hexdigest(),
                "kind": kind,
                "split": split,
                "page_count": len(pages),
                "size_mb": round(len(data) / 2**20, 2),
                "render_version": RENDER_VERSION,
                "docs": [
                    {
                        "start_page": start,
                        "end_page": end,
                        "doc_type": "OTHER",
                        "raw_type": raw_type,
                        "cik": "0000000001",
                        "ticker": ticker,
                        "accession": f"0000000001-24-{number:06d}",
                        "form": "10-K",
                        "report_date": None,
                    }
                    for (ticker, _doc), (start, end), raw_type in zip(docs, ranges, raw_types, strict=True)
                ],
            }
        )
    write_jsonl(manifest_path(settings), entries)
    write_jsonl(
        splits_path(settings),
        (
            {"cik": "0000000001", "ticker": t, "sector": (sectors or {}).get(t, "Tech"), "split": split}
            for t, split in sorted(company_split.items())
        ),
    )
    return entries


def full_packet(packet_id: str, split: str, ticker: str) -> tuple[str, str, str, list]:
    return (packet_id, "full", split, [(ticker, doc) for doc in annual_filing(ticker)])


# --------------------------------------------------------------------------- database


def add_packet(
    engine: Engine, settings: Settings, pages: list, status: PacketStatus = PacketStatus.RECEIVED
) -> int:
    with get_session(engine) as session:
        count = len(session.scalars(select(Email.id)).all()) + 1
        pdf = write_pdf(settings.paths.inbox_dir / str(count) / "1_scan.pdf", pages)
        email = Email(
            message_id=f"<m{count}@test>",
            sender="s@test",
            subject="docs",
            received_at=datetime.now(UTC),
            source=EmailSource.EML,
            raw_path=f"inbox/{count}/raw.eml",
        )
        attachment = Attachment(
            email=email,
            filename="scan.pdf",
            sha256=f"{count:064d}",
            mime="application/pdf",
            size_bytes=pdf.stat().st_size,
            path=to_data_rel(pdf, settings),
            is_pdf=True,
        )
        packet = Packet(attachment=attachment, path=attachment.path, page_count=len(pages), status=status)
        session.add_all([email, attachment, packet])
        session.flush()
        return packet.id


def documents_of(engine: Engine, packet_id: int) -> list[Document]:
    with get_session(engine) as session:
        return list(
            session.scalars(
                select(Document).where(Document.packet_id == packet_id).order_by(Document.doc_index)
            )
        )


def events_of(engine: Engine, packet_id: int) -> list[PipelineEvent]:
    with get_session(engine) as session:
        return list(
            session.scalars(
                select(PipelineEvent).where(PipelineEvent.packet_id == packet_id).order_by(PipelineEvent.id)
            )
        )


def packet_row(engine: Engine, packet_id: int) -> Packet:
    with get_session(engine) as session:
        packet = session.get(Packet, packet_id)
        assert packet is not None
        return packet
