"""Reusable Streamlit components.

Importing this package puts this repository's src/ first on sys.path. The venv may have another worktree
installed in editable mode, and `import quorum` must load this checkout's code.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


def use_repo_src() -> None:
    """Make this repository's src/ sys.path[0] (idempotent)."""
    src = str(SRC_DIR)
    if sys.path[:1] != [src]:
        sys.path[:] = [src, *(p for p in sys.path if p != src)]


use_repo_src()
