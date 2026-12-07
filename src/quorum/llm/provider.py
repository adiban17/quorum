"""LLM provider interface and implementations.

LLM_PROVIDER=none (the default, and the real pipeline's setting) means no LLM: get_provider returns None and
callers fall back to their rules. No real provider client exists yet; any other name logs a warning and is
treated like none.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from quorum.config import Settings

logger = logging.getLogger(__name__)

NO_PROVIDER = "none"


class LlmProvider(Protocol):
    name: str

    def complete_json(self, system: str, prompt: str) -> dict[str, Any]:
        """Send one prompt and return the model's reply parsed as a JSON object. May raise."""
        ...


def get_provider(settings: Settings) -> LlmProvider | None:
    """The configured provider, or None when LLM_PROVIDER is none or not implemented."""
    name = (settings.llm_provider or NO_PROVIDER).strip().lower()
    if name == NO_PROVIDER:
        return None
    logger.warning("LLM_PROVIDER=%s is not implemented yet; treating it as none", name)
    return None
