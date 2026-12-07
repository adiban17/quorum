"""Locate and fetch the documents inside an SEC filing."""

from __future__ import annotations

import html
import logging
import re
from typing import TypedDict

from quorum.sec.client import SecClient, acc_dashed, acc_nodash, cik_int

logger = logging.getLogger(__name__)

ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data/"

# The index-headers page wraps the SGML document list in <PRE> with escaped tags; after html.unescape it is
# "<DOCUMENT>\n<TYPE>8-K\n<SEQUENCE>1\n<FILENAME>x.htm\n<DESCRIPTION>8-K\n<TEXT>\n<a href=...>\n</DOCUMENT>".
_DOCUMENT_BLOCK = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.DOTALL)
_HEADER_TAG = re.compile(r"^<(TYPE|SEQUENCE|FILENAME|DESCRIPTION)>(.*)$", re.MULTILINE)


class FilingDocument(TypedDict):
    type: str
    sequence: int | None
    filename: str
    description: str | None


class FilingIndexError(ValueError):
    """The index-headers page could not be parsed into documents."""


def filing_base_url(cik: int | str, accession: str) -> str:
    return f"{ARCHIVES_BASE}{cik_int(cik)}/{acc_nodash(accession)}/"


def index_headers_url(cik: int | str, accession: str) -> str:
    return f"{filing_base_url(cik, accession)}{acc_dashed(accession)}-index-headers.html"


def document_url(cik: int | str, accession: str, filename: str) -> str:
    name = filename.strip()
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"Not a plain filing document name: {filename!r}")
    return f"{filing_base_url(cik, accession)}{name}"


def parse_index_headers(page: str) -> list[FilingDocument]:
    """Parse every <DOCUMENT> block's TYPE, SEQUENCE, FILENAME and DESCRIPTION.

    Values are stripped and TYPE is upper-cased. Blocks without TYPE or FILENAME are skipped with a warning.
    Raises FilingIndexError if the page has no <DOCUMENT> blocks at all.
    """
    blocks = _DOCUMENT_BLOCK.findall(html.unescape(page))
    if not blocks:
        raise FilingIndexError("No <DOCUMENT> blocks found in index-headers page")

    documents: list[FilingDocument] = []
    for block in blocks:
        header = block.split("<TEXT>", 1)[0]
        tags: dict[str, str] = {}
        for name, value in _HEADER_TAG.findall(header):
            tags.setdefault(name, value.strip())

        doc_type = tags.get("TYPE", "").upper()
        filename = tags.get("FILENAME", "")
        if not doc_type or not filename:
            logger.warning("Skipping document block without TYPE or FILENAME: %r", header.strip()[:120])
            continue
        sequence = tags.get("SEQUENCE", "")
        documents.append(
            FilingDocument(
                type=doc_type,
                sequence=int(sequence) if sequence.isdigit() else None,
                filename=filename,
                description=tags.get("DESCRIPTION") or None,
            )
        )
    return documents


def list_documents(client: SecClient, cik: int | str, accession: str) -> list[FilingDocument]:
    """Fetch a filing's index-headers page (cached forever, kind=archive) and list its documents."""
    documents = parse_index_headers(client.get_text(index_headers_url(cik, accession), "archive"))
    logger.info("Filing cik=%s accession=%s: %d documents", cik, acc_dashed(accession), len(documents))
    return documents
