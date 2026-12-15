"""Extract one document and store its statement pages and extractions: a 10-K end to end (cover fields,
statement pages and the six figures), a 10-Q or 8-K by its cover fields only.

extract_pages is the pure core for a 10-K (a PDF and a page range in, a DocumentExtraction out); the stage, the
evals and the extract-doc CLI helper all use it; extract_cover_fields is its cover-only counterpart for 10-Q /
8-K. extract_document writes rows in the contract reconcile/stage.py reads: company_name, form_type and
period_end (ISO) in raw_text, the six numeric fields in value (full units).
"""

from __future__ import annotations

import logging
from datetime import date

import pymupdf
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from quorum.classify.page_classifier import classify_texts
from quorum.config import Settings, get_settings
from quorum.db.models import Document, Extraction, Packet, StatementPage
from quorum.db.status import ExtractionMethod, Statement
from quorum.extract.cover import TENK, extract_cover
from quorum.extract.llm import JsonLlm, fill_missing
from quorum.extract.rules import PageContext, find_numeric_fields, load_row_labels
from quorum.extract.schema import NUMERIC_FIELDS, DocumentExtraction, ExtractedField
from quorum.paths import resolve_data_path

logger = logging.getLogger(__name__)

COVER_ONLY_FORMS = frozenset({"10-Q", "8-K"})  # cover fields only: no statement pages, no figures
MACHINE_METHODS = (ExtractionMethod.RULES, ExtractionMethod.LLM)


def _period_year(field: ExtractedField | None) -> int | None:
    if field is None or field.raw_text is None:
        return None
    try:
        return date.fromisoformat(field.raw_text).year
    except ValueError:
        return None


def _check_range(pdf: pymupdf.Document, first_page: int, last_page: int) -> None:
    if not 1 <= first_page <= last_page <= pdf.page_count:
        raise ValueError(f"page range {first_page}-{last_page} is outside 1-{pdf.page_count}")


def extract_cover_fields(pdf: pymupdf.Document, first_page: int, last_page: int, form: str) -> DocumentExtraction:
    """The cover fields alone (company_name, form_type, period_end where the form's cover prints one) of a 10-Q
    or 8-K on pages first_page..last_page (1-based in pdf), read from the range's first two pages."""
    _check_range(pdf, first_page, last_page)
    result = DocumentExtraction(first_page=first_page, last_page=last_page, cover_only=True)
    result.fields.update(extract_cover(pdf, first_page, last_page, form))
    return result


def extract_pages(
    pdf: pymupdf.Document,
    first_page: int,
    last_page: int,
    *,
    settings: Settings | None = None,
    provider: JsonLlm | None = None,
    log_context: str = "",
) -> DocumentExtraction:
    """Cover fields, statement pages and the six numeric fields of the 10-K on pages first_page..last_page
    (1-based in pdf). Page numbers in the result are 1-based in pdf."""
    _check_range(pdf, first_page, last_page)
    settings = settings or get_settings()
    texts = [pdf[number - 1].get_text() for number in range(first_page, last_page + 1)]
    result = DocumentExtraction(first_page=first_page, last_page=last_page)
    result.fields.update(extract_cover(pdf, first_page, last_page))
    classified = classify_texts(texts, first_page, log_context)
    result.statements, result.ex13 = classified.hits, classified.ex13

    contexts: dict[Statement, list[PageContext]] = {}
    shared: dict[int, PageContext] = {}  # one table read per page, even when two statements share it
    for statement, hit in result.statements.items():
        for page_no in hit.pages:
            if page_no not in shared:
                previous = texts[page_no - first_page - 1] if page_no > first_page else None
                shared[page_no] = PageContext(page_no, pdf[page_no - 1], texts[page_no - first_page], previous)
            contexts.setdefault(statement, []).append(shared[page_no])

    period_year = _period_year(result.fields.get("period_end"))
    row_labels = load_row_labels(settings.paths.field_concepts)
    result.fields.update(find_numeric_fields(contexts, period_year, row_labels, log_context))
    missing = [name for name in NUMERIC_FIELDS if result.fields.get(name) is None]
    if provider is not None and missing:
        result.fields.update(fill_missing(missing, contexts, provider, period_year, log_context))
    return result


def _human_fields(session: Session, document_id: int) -> set[str]:
    return set(
        session.scalars(
            select(Extraction.field).where(
                Extraction.document_id == document_id, Extraction.method == ExtractionMethod.HUMAN
            )
        )
    )


def _remove_own_rows(session: Session, document_id: int) -> None:
    session.execute(delete(StatementPage).where(StatementPage.document_id == document_id))
    session.execute(
        delete(Extraction).where(Extraction.document_id == document_id, Extraction.method.in_(MACHINE_METHODS))
    )
    session.expire_all()  # relationships loaded earlier must not resurrect the deleted rows


def _row(document_id: int, name: str, field: ExtractedField | None, offset: int) -> Extraction:
    if field is None:
        return Extraction(document_id=document_id, field=name, method=ExtractionMethod.RULES, multiplier=1.0)
    return Extraction(
        document_id=document_id,
        field=name,
        raw_text=field.raw_text,
        value=float(field.value) if field.value is not None else None,
        multiplier=float(field.multiplier),
        page_no=field.page_no - offset if field.page_no is not None else None,
        bbox=list(field.bbox) if field.bbox else None,
        method=field.method,
        confidence=field.confidence,
    )


def extract_document(
    session: Session, document_id: int, settings: Settings | None = None, provider: JsonLlm | None = None
) -> DocumentExtraction | None:
    """Extract a document and store its statement_pages and one extraction row per field it looks for.

    A 10-K gets statement pages and all nine fields; a 10-Q or 8-K only the three cover fields (no statement
    pages, no figures). The document's earlier statement_pages and rules/llm extractions are deleted first, so a
    re-run is safe. Fields with a human correction get no new row, so the correction stays the newest. Fields
    that were not found are stored with value and raw_text NULL. Page numbers are stored 1-based within the
    document. Other documents (exhibits, OTHER, unclassified) only lose their old rows and return None.
    Flushes, never commits.
    """
    settings = settings or get_settings()
    document = session.get(Document, document_id)
    if document is None:
        raise LookupError(f"document {document_id} not found")
    packet_id = document.packet_id
    _remove_own_rows(session, document_id)
    document = session.get(Document, document_id)
    assert document is not None
    form = (document.doc_type or "").strip().upper()
    if form != TENK and form not in COVER_ONLY_FORMS:
        logger.info("packet_id=%s document=%s: doc_type %r is not extracted", packet_id, document_id, document.doc_type)
        session.flush()
        return None

    packet = session.get(Packet, packet_id)
    assert packet is not None
    log_context = f"packet_id={packet_id} document={document_id}"
    with pymupdf.open(resolve_data_path(packet.path, settings)) as pdf:
        if form == TENK:
            result = extract_pages(
                pdf,
                document.start_page,
                document.end_page,
                settings=settings,
                provider=provider,
                log_context=log_context,
            )
        else:
            result = extract_cover_fields(pdf, document.start_page, document.end_page, form)

    offset = document.start_page - 1
    for statement, hit in result.statements.items():
        for page_no in hit.pages:
            session.add(
                StatementPage(document_id=document_id, statement=statement, page_no=page_no - offset, score=hit.score)
            )
    human = _human_fields(session, document_id)
    for name in result.field_names():
        if name in human:
            continue
        session.add(_row(document_id, name, result.fields.get(name), offset))
    session.flush()
    found = result.found()
    if result.cover_only:
        logger.info(
            "packet_id=%s document=%s: %s pages %d-%d, cover only, %d/%d fields found%s",
            packet_id,
            document_id,
            form,
            document.start_page,
            document.end_page,
            len(found),
            len(result.field_names()),
            f", human kept for {', '.join(sorted(human))}" if human else "",
        )
        return result
    logger.info(
        "packet_id=%s document=%s: 10-K pages %d-%d, statements %s, %d/%d fields found%s%s",
        packet_id,
        document_id,
        document.start_page,
        document.end_page,
        ", ".join(f"{s.value} p{hit.pages[0] - offset}" for s, hit in result.statements.items()) or "none",
        len(found),
        len(result.field_names()),
        f", human kept for {', '.join(sorted(human))}" if human else "",
        " (statements in EX-13, not handled)" if result.ex13 else "",
    )
    return result
