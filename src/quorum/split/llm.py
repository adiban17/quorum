"""LLM-assisted packet splitter. Without a provider (LLM_PROVIDER=none) it returns the rules output."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from quorum.config import Settings
from quorum.llm.provider import LlmProvider, get_provider
from quorum.pdfutils.pages import PageFeatures
from quorum.split.base import normalise_starts
from quorum.split.rules import RulesSplitter

logger = logging.getLogger(__name__)

WINDOW_PAGES = 6
WINDOW_OVERLAP = 1
LINES_PER_PAGE = 25

SYSTEM_PROMPT = (
    "You split scanned packets of SEC filings into documents. A document is a filing's main form "
    "(10-K, 10-Q, 8-K), an exhibit, a certification or a press release. You see consecutive pages, the "
    'first lines of each. Answer only with JSON: {"starts": [page numbers that begin a new document]}.'
)


def window_starts(page_count: int) -> list[int]:
    """0-based first page of each window: windows of WINDOW_PAGES overlapping by WINDOW_OVERLAP."""
    step = WINDOW_PAGES - WINDOW_OVERLAP
    starts = [0]
    while starts[-1] + WINDOW_PAGES < page_count:
        starts.append(starts[-1] + step)
    return starts if page_count > 0 else []


def window_prompt(pages: Sequence[PageFeatures]) -> str:
    parts = []
    for number, page in enumerate(pages, start=1):
        lines = [line for line in (raw.strip() for raw in page.text.splitlines()) if line][:LINES_PER_PAGE]
        parts.append(f"=== Page {number} ===\n" + "\n".join(lines))
    parts.append(
        f"Which of pages 1-{len(pages)} begin a new document? Page 1 may continue an earlier page; "
        'list it only if it clearly starts a document. Reply as {"starts": [...]}.'
    )
    return "\n\n".join(parts)


def parse_starts(reply: object, window_size: int) -> list[int]:
    """Window-local 1-based page numbers from {"starts": [...]}. Raises TypeError for any other shape."""
    if not isinstance(reply, dict) or not isinstance(reply.get("starts"), list):
        raise TypeError(f"expected {{'starts': [...]}}, got {reply!r:.200}")
    result = []
    for value in reply["starts"]:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"page number {value!r} is not an integer")
        if 1 <= value <= window_size:
            result.append(value)
    return result


class LlmSplitter:
    def __init__(self, settings: Settings, provider: LlmProvider | None = None) -> None:
        self.provider = provider if provider is not None else get_provider(settings)
        self.rules = RulesSplitter()
        if self.provider is None:
            logger.warning(
                "split method llm: no LLM provider (LLM_PROVIDER=%s); using the rules splitter",
                settings.llm_provider,
            )

    @property
    def method(self) -> str:
        return "llm" if self.provider is not None else self.rules.method

    def predict_starts(self, pages: Sequence[PageFeatures]) -> list[int]:
        rules_starts = self.rules.predict_starts(pages)
        if self.provider is None:
            return rules_starts
        starts: set[int] = set()
        for first in window_starts(len(pages)):
            window = pages[first : first + WINDOW_PAGES]
            # The overlap page belongs to the previous window; this one only sees it as context.
            owned_from = first + (WINDOW_OVERLAP if first > 0 else 0)
            owned = range(owned_from, first + len(window))
            try:
                local = parse_starts(
                    self.provider.complete_json(SYSTEM_PROMPT, window_prompt(window)), len(window)
                )
                starts.update(first + n - 1 for n in local if first + n - 1 in owned)
            except Exception as exc:  # noqa: BLE001 - a bad window must never stop the split
                logger.warning(
                    "LLM split window at page %d failed (%s: %s); using rules for pages %d-%d",
                    first + 1,
                    type(exc).__name__,
                    exc,
                    owned.start + 1,
                    owned.stop,
                )
                starts.update(s for s in rules_starts if s in owned)
        return normalise_starts(starts, len(pages))
