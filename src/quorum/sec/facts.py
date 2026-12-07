"""Fetch and query SEC XBRL company facts."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import delete
from sqlalchemy.orm import Session

from quorum.config import ConfigError
from quorum.db.models import XbrlFact
from quorum.db.repo import insert_rows
from quorum.sec.client import SecClient, pad_cik

logger = logging.getLogger(__name__)

COMPANYFACTS_BASE = "https://data.sec.gov/api/xbrl/companyfacts/"
TAXONOMY = "us-gaap"


@dataclass(frozen=True)
class FactsSyncResult:
    cik: str
    concepts_found: int
    facts_written: int
    duplicates_dropped: int


def companyfacts_url(cik: int | str) -> str:
    return f"{COMPANYFACTS_BASE}CIK{pad_cik(cik)}.json"


def load_field_concept_map(path: Path) -> dict[str, list[str]]:
    """Return {field: [concepts in priority order]} from field_concepts.yaml."""
    if not path.is_file():
        raise ConfigError(f"Field concepts file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, dict) or not fields:
        raise ConfigError(f"{path} must have a non-empty 'fields' mapping")
    result: dict[str, list[str]] = {}
    for name, spec in fields.items():
        names = spec.get("concepts") if isinstance(spec, dict) else None
        if not isinstance(names, list) or not names or not all(isinstance(c, str) and c for c in names):
            raise ConfigError(f"{path}: field {name!r} needs a non-empty 'concepts' list of strings")
        result[name] = list(names)
    return result


def load_field_concepts(path: Path) -> frozenset[str]:
    """Return every XBRL concept named under fields.<name>.concepts in field_concepts.yaml."""
    return frozenset(c for concepts in load_field_concept_map(path).values() for c in concepts)


def _optional_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def parse_company_facts(
    data: Mapping[str, Any], cik: str, concepts: Collection[str]
) -> tuple[list[dict[str, Any]], int, int]:
    """Flatten facts.us-gaap.<concept>.units.<unit>[] for the configured concepts.

    Returns (rows, concepts_found, duplicates_dropped). Rows repeating the xbrl_facts unique key
    (cik, concept, unit, start, end, accn) within the file are dropped, first one wins.
    """
    gaap = data.get("facts", {}).get(TAXONOMY, {})
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    found = duplicates = 0
    for concept in sorted(c for c in gaap if c in concepts):
        found += 1
        for unit, facts in gaap[concept].get("units", {}).items():
            for fact in facts:
                start = _optional_date(fact.get("start"))
                end = date.fromisoformat(fact["end"])
                key = (concept, unit, start, end, fact["accn"])
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                rows.append(
                    {
                        "cik": cik,
                        "taxonomy": TAXONOMY,
                        "concept": concept,
                        "unit": unit,
                        "start": start,
                        "end": end,
                        "val": float(fact["val"]),
                        "accn": fact["accn"],
                        "fy": fact.get("fy"),
                        "fp": fact.get("fp") or None,
                        "form": fact.get("form") or None,
                        "filed": date.fromisoformat(fact["filed"]),
                    }
                )
    return rows, found, duplicates


def sync_facts(client: SecClient, session: Session, cik: int | str) -> FactsSyncResult:
    """Replace a company's xbrl_facts with the configured us-gaap concepts. Does not commit.

    Existing rows are only deleted once the new response is fetched and yields at least one row, so a
    failed request or an empty response never wipes facts already stored.
    """
    cik = pad_cik(cik)
    data = client.get_json(companyfacts_url(cik), "facts")
    concepts = load_field_concepts(client.settings.paths.field_concepts)
    rows, found, duplicates = parse_company_facts(data, cik, concepts)

    if not rows:
        logger.warning("Facts cik=%s: no rows for the configured concepts; existing facts kept", cik)
        return FactsSyncResult(cik, found, 0, duplicates)

    session.execute(delete(XbrlFact).where(XbrlFact.cik == cik))
    written = insert_rows(session, XbrlFact, rows)
    session.flush()
    logger.info(
        "Facts cik=%s: %d facts written for %d concepts (%d in-file duplicates dropped)",
        cik,
        written,
        found,
        duplicates,
    )
    return FactsSyncResult(cik, found, written, duplicates)
