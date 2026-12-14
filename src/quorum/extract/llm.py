"""LLM-assisted extraction for numeric fields the rules missed, kept only when its quotes are verbatim.

Only used when LLM_PROVIDER is not none. The provider protocol mirrors quorum.llm.provider.LlmProvider from
Phase 4 (complete_json(system, prompt) -> dict); provider_for is replaced by that module's get_provider in
Phase 8, after the branches merge.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any, Protocol

from quorum.config import Settings
from quorum.db.status import ExtractionMethod, Statement
from quorum.extract.normalize import page_multiplier, parse_number, scale
from quorum.extract.rules import PageContext
from quorum.extract.schema import CONF_LLM, FIELD_STATEMENT, PER_SHARE_FIELDS, ExtractedField

logger = logging.getLogger(__name__)

NO_PROVIDER = "none"
MAX_PAGE_CHARS = 12_000

FIELD_DESCRIPTIONS: dict[str, str] = {
    "revenue": "total revenue or total net sales for the year (one single total line, not a component)",
    "net_income": "net income attributable to the company (not to noncontrolling interests)",
    "eps_diluted": "diluted earnings per share",
    "total_assets": "total assets",
    "cash_and_equivalents": "cash and cash equivalents on the balance sheet",
    "operating_cash_flow": "net cash provided by (used in) operating activities",
}

SYSTEM_PROMPT = (
    "You read one page of a company's 10-K financial statements and find one value. Quote text exactly as it "
    "is printed on the page. Answer only with JSON: "
    '{"row_label_quote": "...", "raw_value": "...", "column_header": "..."}. '
    "If the page does not show the value, answer with null for every key."
)


class JsonLlm(Protocol):
    name: str

    def complete_json(self, system: str, prompt: str) -> dict[str, Any]:
        """Send one prompt and return the reply parsed as a JSON object. May raise."""
        ...


def provider_for(settings: Settings) -> JsonLlm | None:
    """None for LLM_PROVIDER=none. No client exists on this branch yet, so any other value logs and gives None."""
    name = (settings.llm_provider or NO_PROVIDER).strip().lower()
    if name == NO_PROVIDER:
        return None
    logger.warning("LLM_PROVIDER=%s has no client yet; extraction runs rules only", name)
    return None


def _collapse(text: str) -> str:
    return " ".join(text.split())


def build_prompt(name: str, page_text: str, period_year: int | None) -> str:
    year = f"the fiscal year {period_year}" if period_year else "the most recent fiscal year"
    return (
        f"Field: {FIELD_DESCRIPTIONS[name]}, for {year}.\n"
        "row_label_quote: the row label exactly as printed. raw_value: the number exactly as printed in that row "
        "(keep parentheses for negatives). column_header: the header of the column you used.\n\n"
        f"=== Page ===\n{page_text[:MAX_PAGE_CHARS]}"
    )


def verified_answer(reply: object, page_text: str) -> tuple[str, str] | None:
    """(row_label_quote, raw_value) when the reply has both as non-empty strings that appear word for word
    (whitespace collapsed) in the page text and raw_value parses as a number; else None."""
    if not isinstance(reply, dict):
        return None
    label, raw = reply.get("row_label_quote"), reply.get("raw_value")
    if not isinstance(label, str) or not isinstance(raw, str) or not isinstance(reply.get("column_header"), str):
        return None
    label, raw = _collapse(label), _collapse(raw)
    page = _collapse(page_text)
    if not label or not raw or label not in page or raw not in page:
        return None
    if parse_number(raw) is None:
        return None
    return label, raw


def _bbox(context: PageContext, label: str, raw: str) -> list[float] | None:
    labels = context.page.search_for(label)
    values = context.page.search_for(raw)
    for label_rect in labels:
        same_line = [
            v for v in values if label_rect.y0 - 3 <= (v.y0 + v.y1) / 2 <= label_rect.y1 + 3 and v.x0 >= label_rect.x0
        ]
        if same_line:
            rect = min(same_line, key=lambda v: v.x0)
            return [round(rect.x0, 2), round(rect.y0, 2), round(rect.x1, 2), round(rect.y1, 2)]
    return None


def fill_missing(
    missing: Sequence[str],
    contexts: Mapping[Statement, Sequence[PageContext]],
    provider: JsonLlm | None,
    period_year: int | None,
    log_context: str = "",
) -> dict[str, ExtractedField]:
    """Ask the provider for each missing numeric field on its statement's pages; the first verified answer wins.
    Provider errors and unverifiable answers are logged and skipped."""
    found: dict[str, ExtractedField] = {}
    if provider is None:
        return found
    for name in missing:
        if name not in FIELD_STATEMENT:
            continue
        per_share = name in PER_SHARE_FIELDS
        for context in contexts.get(FIELD_STATEMENT[name], ()):
            try:
                reply = provider.complete_json(SYSTEM_PROMPT, build_prompt(name, context.text, period_year))
            except Exception:  # any provider failure only loses the LLM fallback for this page
                logger.exception("%s: LLM call for %s on page %d failed", log_context, name, context.page_no)
                continue
            answer = verified_answer(reply, context.text)
            if answer is None:
                logger.info(
                    "%s: LLM answer for %s on page %d rejected (not verbatim): %s",
                    log_context,
                    name,
                    context.page_no,
                    json.dumps(reply, default=str)[:200],
                )
                continue
            label, raw = answer
            multiplier = Decimal(1) if per_share else page_multiplier(context.text, context.previous_text)[0]
            found[name] = ExtractedField(
                name=name,
                raw_text=raw,
                value=scale(parse_number(raw), multiplier, per_share),
                multiplier=multiplier,
                page_no=context.page_no,
                bbox=_bbox(context, label, raw),
                method=ExtractionMethod.LLM,
                confidence=CONF_LLM,
                row_label=label,
            )
            break
    return found
