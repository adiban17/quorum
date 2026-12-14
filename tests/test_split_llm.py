"""Tests for quorum.split.llm and quorum.llm.provider. No real LLM: a fake provider answers."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from quorum.config import Settings
from quorum.llm.provider import get_provider
from quorum.pdfutils.pages import PageFeatures
from quorum.split.llm import LlmSplitter, parse_starts, window_starts
from quorum.split.rules import RulesSplitter

FILLER = "Ordinary page text with enough characters to not be blank."


def pages(n: int, exhibits: tuple[int, ...] = ()) -> list[PageFeatures]:
    result = []
    for i in range(n):
        lines = [f"EXHIBIT {i}" if i in exhibits else f"Body page {i}", FILLER]
        result.append(PageFeatures(index=i, text="\n".join(lines), top_lines=lines, char_count=80))
    return result


class FakeProvider:
    name = "fake"

    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies
        self.prompts: list[str] = []

    def complete_json(self, system: str, prompt: str) -> dict[str, Any]:
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_provider_none_falls_back_to_rules(sec_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    assert get_provider(sec_settings) is None
    with caplog.at_level(logging.WARNING):
        splitter = LlmSplitter(sec_settings)
        doc = pages(8, exhibits=(3, 6))
        starts = splitter.predict_starts(doc)
        splitter.predict_starts(doc)

    assert splitter.method == "rules"
    assert starts == RulesSplitter().predict_starts(doc) == [0, 3, 6]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "rules" in warnings[0].getMessage()


def test_unknown_provider_is_treated_as_none(
    sec_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    settings = sec_settings.model_copy(update={"llm_provider": "someday"})
    with caplog.at_level(logging.WARNING):
        assert get_provider(settings) is None
    assert "not implemented" in caplog.text


def test_window_starts() -> None:
    assert window_starts(0) == []
    assert window_starts(6) == [0]
    assert window_starts(7) == [0, 5]
    assert window_starts(11) == [0, 5]
    assert window_starts(12) == [0, 5, 10]


def test_parse_starts() -> None:
    assert parse_starts({"starts": [1, 3, 9]}, 6) == [1, 3]
    for bad in ({"starts": "1"}, {"pages": [1]}, ["1"], {"starts": [1.5]}, {"starts": [True]}):
        with pytest.raises(TypeError):
            parse_starts(bad, 6)


def test_windows_overlap_and_local_page_numbers(sec_settings: Settings) -> None:
    # 11 pages: window 1 = pages 0-5, window 2 = pages 5-10 (page 5 is context there).
    provider = FakeProvider([{"starts": [1, 4]}, {"starts": [1, 3]}])
    splitter = LlmSplitter(sec_settings, provider)

    starts = splitter.predict_starts(pages(11))

    assert splitter.method == "llm"
    assert starts == [0, 3, 7]  # window 2's page 1 (= page 5) is ignored; its page 3 is page 7
    assert len(provider.prompts) == 2
    assert "=== Page 6 ===" in provider.prompts[0] and "=== Page 7 ===" not in provider.prompts[0]
    assert "Body page 5" in provider.prompts[1].split("=== Page 2 ===")[0]


def test_bad_window_uses_rules_for_its_pages(
    sec_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    provider = FakeProvider([{"starts": [2]}, ValueError("not json")])
    splitter = LlmSplitter(sec_settings, provider)

    with caplog.at_level(logging.WARNING):
        starts = splitter.predict_starts(pages(11, exhibits=(4, 8)))

    assert starts == [0, 1, 8]  # window 1 from the LLM; window 2 (pages 6-11) from the rules
    assert "using rules for pages 7-11" in caplog.text


def test_page_text_is_limited_to_25_lines(sec_settings: Settings) -> None:
    long_page = PageFeatures(index=0, text="\n".join(f"row {i}" for i in range(40)), char_count=200)
    provider = FakeProvider([{"starts": []}])
    LlmSplitter(sec_settings, provider).predict_starts([long_page])
    assert "row 24" in provider.prompts[0] and "row 25" not in provider.prompts[0]
