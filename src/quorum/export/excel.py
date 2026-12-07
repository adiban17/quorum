"""Export extracted 10-K figures to Excel: one row per 10-K document."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from quorum.config import Settings
from quorum.db.models import Attachment, Company, Document, Email, Packet
from quorum.extract.schema import NUMERIC_FIELDS
from quorum.fileio import write_atomic
from quorum.reconcile.stage import latest_extractions

logger = logging.getLogger(__name__)

EXCEL_NAME = "extractions.xlsx"
SHEET_NAME = "10-K extractions"
COLUMNS: tuple[str, ...] = (
    "email_subject",
    "packet_id",
    "attachment",
    "document_id",
    "company",
    "form",
    "period_end",
    *NUMERIC_FIELDS,
    "filing_status",
)


def default_path(settings: Settings) -> Path:
    return settings.project_root / "reports" / EXCEL_NAME


def extraction_rows(session: Session) -> list[dict[str, object]]:
    """One record per 10-K document (packet, then document order). company is the matched registry name when the
    document was reconciled to a company, else the extracted company_name; figures are the newest extractions."""
    stmt = (
        select(Document, Email.subject, Attachment.filename)
        .join(Packet, Document.packet_id == Packet.id)
        .join(Attachment, Packet.attachment_id == Attachment.id)
        .join(Email, Attachment.email_id == Email.id)
        .where(func.upper(func.trim(Document.doc_type)) == "10-K")
        .order_by(Document.packet_id, Document.doc_index, Document.id)
    )
    records = []
    for document, subject, filename in session.execute(stmt):
        latest = latest_extractions(session, document.id)
        recon = document.reconciliation

        def text(name: str, latest: dict = latest) -> str | None:
            row = latest.get(name)
            return row.raw_text if row is not None else None

        company = text("company_name")
        if recon is not None and recon.matched_cik is not None:
            registry = session.get(Company, recon.matched_cik)
            company = registry.name if registry is not None else company
        record: dict[str, object] = {
            "email_subject": subject,
            "packet_id": document.packet_id,
            "attachment": filename,
            "document_id": document.id,
            "company": company,
            "form": text("form_type"),
            "period_end": text("period_end"),
        }
        for name in NUMERIC_FIELDS:
            row = latest.get(name)
            record[name] = row.value if row is not None else None
        record["filing_status"] = recon.filing_status.value if recon is not None else None
        records.append(record)
    return records


def export_extractions(session: Session, path: Path) -> int:
    """Write the 10-K extractions workbook atomically; returns the number of data rows."""
    records = extraction_rows(session)
    frame = pd.DataFrame(records, columns=list(COLUMNS))
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name=SHEET_NAME, index=False)
    write_atomic(path, buffer.getvalue())
    logger.info("export-excel: %d 10-K rows written to %s", len(records), path)
    return len(records)
