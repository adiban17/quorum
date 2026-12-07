"""Display formatting shared by the pages."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pandas as pd


def local_times(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """A copy with UTC datetime columns shown as naive system-local times."""
    out = df.copy()
    tz = datetime.now().astimezone().tzinfo
    for column in columns:
        if column in out.columns and not out.empty:
            out[column] = pd.to_datetime(out[column], utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    return out


def amount(value: Any, field: str | None = None) -> str:
    """A field value for display: per-share values with 2 decimals, money as whole numbers with commas."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    number = float(value)
    if field is not None and field.startswith("eps"):
        return f"{number:,.2f}"
    return f"{number:,.0f}"


def percent(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{float(value):+.{digits}f}%"


def age(seconds: float | None) -> str:
    if seconds is None:
        return "never"
    if seconds < 90:
        return f"{seconds:.0f}s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.1f} h ago"
