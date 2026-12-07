"""Compare extracted fields with SEC XBRL facts."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from quorum.config import ConfigError, Settings, get_settings
from quorum.db.models import XbrlFact
from quorum.db.status import FieldCheckStatus

logger = logging.getLogger(__name__)

# Numeric fields checked against XBRL, in field_checks order. Phase 6 writes them as extractions.value.
MONEY_FIELDS = ("revenue", "net_income", "total_assets", "cash_and_equivalents", "operating_cash_flow")
EPS_FIELDS = ("eps_diluted",)
CHECK_FIELDS = ("revenue", "net_income", "eps_diluted", "total_assets", "cash_and_equivalents", "operating_cash_flow")


@dataclass(frozen=True)
class FieldSpec:
    unit: str
    duration: bool
    concepts: tuple[str, ...]


def load_field_specs(path: Path) -> dict[str, FieldSpec]:
    """Field -> XBRL unit, duration flag and concepts in priority order, from field_concepts.yaml."""
    return dict(_load_field_specs(path.resolve()))


@lru_cache(maxsize=4)
def _load_field_specs(path: Path) -> tuple[tuple[str, FieldSpec], ...]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read field concepts {path}: {exc}") from exc
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, dict):
        raise ConfigError(f"{path} has no 'fields' mapping")
    specs: list[tuple[str, FieldSpec]] = []
    for name, raw in fields.items():
        try:
            specs.append(
                (
                    str(name),
                    FieldSpec(
                        unit=str(raw["unit"]),
                        duration=bool(raw.get("duration", True)),
                        concepts=tuple(str(c) for c in raw["concepts"]),
                    ),
                )
            )
        except (KeyError, TypeError) as exc:
            raise ConfigError(f"{path}: field {name!r} needs unit and concepts") from exc
    return tuple(specs)


def _in_window(fact: XbrlFact, settings: Settings, form: str, duration: bool) -> bool:
    if not duration:
        return fact.start is None
    if fact.start is None:
        return False
    if form == "10-K":
        days = (fact.end - fact.start).days
        return settings.reconcile.annual_min_days <= days <= settings.reconcile.annual_max_days
    return True


def sec_value(
    session: Session,
    cik: str,
    field: str,
    accession: str,
    period_end: date,
    form: str,
    settings: Settings | None = None,
) -> tuple[float, str] | None:
    """The filed XBRL value for one field: (value, concept), or None.

    Concepts are tried in field_concepts.yaml priority order; the first with a qualifying fact wins. A fact
    qualifies when it has the field's unit and accn == accession, is an instant (balance fields) or a duration
    (for a 10-K: annual_min_days..annual_max_days long), and its end is period_end, or else within
    report_date_tolerance_days of it (closest end, then earlier end, then id).
    """
    settings = settings or get_settings()
    spec = load_field_specs(settings.paths.field_concepts).get(field)
    if spec is None:
        raise ValueError(f"unknown field {field!r}: not in {settings.paths.field_concepts}")
    tolerance = settings.reconcile.report_date_tolerance_days
    facts = session.scalars(
        select(XbrlFact).where(
            XbrlFact.cik == cik,
            XbrlFact.accn == accession,
            XbrlFact.unit == spec.unit,
            XbrlFact.concept.in_(spec.concepts),
        )
    ).all()
    for concept in spec.concepts:
        candidates = [
            f
            for f in facts
            if f.concept == concept
            and abs((f.end - period_end).days) <= tolerance
            and _in_window(f, settings, form, spec.duration)
        ]
        if candidates:
            best = min(candidates, key=lambda f: (abs((f.end - period_end).days), f.end, f.id))
            return float(best.val), concept
    return None


def _within(diff: float, tolerance: float) -> bool:
    """diff <= tolerance, counting a diff equal to the tolerance up to float noise as within it."""
    return diff <= tolerance or math.isclose(diff, tolerance, rel_tol=1e-9, abs_tol=1e-12)


def compare(
    field: str, extracted: float | None, sec: float | None, settings: Settings | None = None
) -> tuple[FieldCheckStatus, float | None]:
    """(status, rel_diff). rel_diff is signed (extracted - sec) / |sec|, None when it cannot be computed.

    Money fields match within money_rel_tol relative difference, EPS within eps_abs_tol absolute difference.
    """
    if sec is None:
        return FieldCheckStatus.NOT_IN_SEC, None
    if extracted is None:
        return FieldCheckStatus.NOT_EXTRACTED, None
    cfg = (settings or get_settings()).reconcile
    rel_diff = (extracted - sec) / abs(sec) if sec != 0 else None
    if field in EPS_FIELDS:
        ok = _within(abs(extracted - sec), cfg.eps_abs_tol)
    elif field in MONEY_FIELDS:
        ok = extracted == 0 if rel_diff is None else _within(abs(rel_diff), cfg.money_rel_tol)
    else:
        raise ValueError(f"unknown field {field!r}")
    return (FieldCheckStatus.MATCH if ok else FieldCheckStatus.MISMATCH), rel_diff
