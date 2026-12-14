"""Optional hooks into pipeline code that other phases are still building."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

ORCHESTRATOR = "quorum.pipeline.orchestrator"


def find_run_once(module_name: str = ORCHESTRATOR) -> Callable[..., Any] | None:
    """quorum.pipeline.orchestrator.run_once if that module exists and defines it, else None."""
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    run_once = getattr(module, "run_once", None)
    return run_once if callable(run_once) else None
