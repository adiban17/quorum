"""Pydantic schemas and field names for extracted fields."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from pydantic import BaseModel, Field, field_validator

from quorum.db.status import ExtractionMethod, Statement
from quorum.reconcile.facts_check import CHECK_FIELDS, EPS_FIELDS

COVER_FIELDS: tuple[str, ...] = ("company_name", "form_type", "period_end")
NUMERIC_FIELDS: tuple[str, ...] = CHECK_FIELDS  # the six fields reconcile checks against XBRL, read from value
ALL_FIELDS: tuple[str, ...] = (*COVER_FIELDS, *NUMERIC_FIELDS)
PER_SHARE_FIELDS: frozenset[str] = frozenset(EPS_FIELDS)

FIELD_STATEMENT: dict[str, Statement] = {
    "revenue": Statement.INCOME,
    "net_income": Statement.INCOME,
    "eps_diluted": Statement.INCOME,
    "total_assets": Statement.BALANCE,
    "cash_and_equivalents": Statement.BALANCE,
    "operating_cash_flow": Statement.CASH_FLOW,
}

CONF_EXACT = 0.95  # exact synonym in the period_end-year column; also a cover regex hit
CONF_WEAK = 0.75  # fuzzy synonym, fallback column, or no units found for a money field
CONF_LLM = 0.70  # an LLM answer that passed the verbatim check


class ExtractedField(BaseModel):
    """One extracted field. page_no is 1-based in the PDF that was read; bbox is [x0, y0, x1, y1] in points."""

    name: str
    raw_text: str | None = None
    value: Decimal | None = None
    multiplier: Decimal = Decimal(1)
    page_no: int | None = Field(None, ge=1)
    bbox: list[float] | None = None
    method: ExtractionMethod = ExtractionMethod.RULES
    confidence: float | None = Field(None, ge=0, le=1)
    row_label: str | None = None  # the printed row label that matched (debugging and eval only, not stored)

    @field_validator("bbox")
    @classmethod
    def _four_values(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and len(value) != 4:
            raise ValueError(f"bbox needs 4 values [x0, y0, x1, y1], got {len(value)}")
        return value

    @field_validator("method")
    @classmethod
    def _machine_method(cls, value: ExtractionMethod) -> ExtractionMethod:
        if value == ExtractionMethod.HUMAN:
            raise ValueError("extraction never writes method=human; that is the Verification page's")
        return value


@dataclass(frozen=True)
class StatementHit:
    pages: list[int]  # 1-based in the PDF that was read; the main page first, then continuation pages
    score: float


@dataclass
class DocumentExtraction:
    """Everything extracted from one page range: a 10-K's cover fields, statements and figures, or (cover_only) a
    10-Q's or 8-K's cover fields alone. Page numbers are 1-based in the PDF that was read."""

    first_page: int
    last_page: int
    statements: dict[Statement, StatementHit] = field(default_factory=dict)
    fields: dict[str, ExtractedField | None] = field(default_factory=dict)
    ex13: bool = False  # the statements look incorporated from an EX-13 exhibit (not handled in v1)
    cover_only: bool = False  # a 10-Q / 8-K: only COVER_FIELDS were looked for

    def field_names(self) -> tuple[str, ...]:
        """The fields this extraction looked for (and the stage writes rows for)."""
        return COVER_FIELDS if self.cover_only else ALL_FIELDS

    def found(self) -> list[str]:
        return [name for name in self.field_names() if self.fields.get(name) is not None]
