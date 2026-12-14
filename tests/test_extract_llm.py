"""quorum.extract.llm with a fake provider: verbatim check, scaling, boxes and provider selection."""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

import pytest

from extract_support import build_pdf, cover_page, income_page
from quorum.config import Settings
from quorum.db.status import ExtractionMethod
from quorum.extract.llm import verified_answer
from quorum.extract.stage import extract_pages
from quorum.llm.provider import get_provider


class FakeProvider:
    name = "fake"

    def __init__(self, replies: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.replies = replies or {}
        self.error = error
        self.prompts: list[str] = []

    def complete_json(self, system: str, prompt: str) -> dict[str, Any]:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        for key, reply in self.replies.items():
            if key in prompt:
                return reply
        return {"row_label_quote": None, "raw_value": None, "column_header": None}


def _turnover_pdf():  # revenue printed under a label no synonym covers
    return build_pdf([cover_page(), income_page(revenue_label="Turnover")])


def _run(provider: FakeProvider, settings: Settings):
    pdf = _turnover_pdf()
    return extract_pages(pdf, 1, pdf.page_count, settings=settings, provider=provider)


REVENUE_KEY = "total revenue or total net sales"


def test_verbatim_answer_accepted(sec_settings: Settings) -> None:
    provider = FakeProvider(
        {REVENUE_KEY: {"row_label_quote": "Turnover", "raw_value": "391,035", "column_header": "2024"}}
    )
    result = _run(provider, sec_settings)
    found = result.fields["revenue"]
    assert found is not None
    assert found.method == ExtractionMethod.LLM and found.confidence == 0.70
    assert found.value == Decimal(391_035) * 10**6 and found.raw_text == "391,035" and found.page_no == 2
    assert found.bbox is not None and found.bbox[2] > 300
    assert result.fields["net_income"] is not None and result.fields["net_income"].method == ExtractionMethod.RULES
    assert len(provider.prompts) == 1  # only the missing field is asked for


def test_invented_value_rejected(sec_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    provider = FakeProvider(
        {REVENUE_KEY: {"row_label_quote": "Turnover", "raw_value": "999,999", "column_header": "2024"}}
    )
    with caplog.at_level(logging.INFO, logger="quorum.extract.llm"):
        result = _run(provider, sec_settings)
    assert result.fields["revenue"] is None
    assert "rejected" in caplog.text


def test_invented_label_rejected(sec_settings: Settings) -> None:
    provider = FakeProvider(
        {REVENUE_KEY: {"row_label_quote": "Total revenues", "raw_value": "391,035", "column_header": "2024"}}
    )
    assert _run(provider, sec_settings).fields["revenue"] is None


def test_provider_error_is_skipped(sec_settings: Settings) -> None:
    result = _run(FakeProvider(error=RuntimeError("rate limited")), sec_settings)
    assert result.fields["revenue"] is None and result.fields["net_income"] is not None


def test_no_provider_means_no_calls(sec_settings: Settings) -> None:
    pdf = _turnover_pdf()
    assert extract_pages(pdf, 1, pdf.page_count, settings=sec_settings).fields["revenue"] is None


@pytest.mark.parametrize(
    "reply",
    [
        None,
        "391,035",
        {"row_label_quote": "Turnover", "raw_value": "391,035"},  # no column_header
        {"row_label_quote": "", "raw_value": "391,035", "column_header": "2024"},
        {"row_label_quote": "Turnover", "raw_value": "n/a", "column_header": "2024"},
        {"row_label_quote": "Turnover", "raw_value": 391035, "column_header": "2024"},
    ],
)
def test_verified_answer_rejects_bad_shapes(reply: object) -> None:
    assert verified_answer(reply, "Turnover 391,035 n/a") is None


def test_verified_answer_collapses_whitespace() -> None:
    reply = {"row_label_quote": "Net  cash from\noperations", "raw_value": "1,234", "column_header": "2024"}
    assert verified_answer(reply, "Net cash from operations\n 1,234") == ("Net cash from operations", "1,234")


def test_extraction_provider_is_get_provider(sec_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    """LLM_PROVIDER none (the default) means no LLM calls; an unimplemented name warns and is treated as none."""
    assert sec_settings.llm_provider == "none"
    assert get_provider(sec_settings) is None
    other = sec_settings.model_copy(update={"llm_provider": "anthropic"})
    with caplog.at_level(logging.WARNING, logger="quorum.llm.provider"):
        assert get_provider(other) is None
    assert "not implemented" in caplog.text
