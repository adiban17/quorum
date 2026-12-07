"""One colour per status value, the same on every page."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import Any

import pandas as pd
import streamlit as st
from pandas.io.formats.style import Styler

from quorum.db.status import (
    Decision,
    EmailSource,
    EntityStatus,
    EventStatus,
    ExtractionMethod,
    FieldCheckStatus,
    FilingStatus,
    PacketStatus,
    Queue,
    Statement,
)

# (background, text)
GREEN = ("#d1f2dc", "#14532d")
AMBER = ("#fdeccc", "#7c4a03")
RED = ("#fbd5d5", "#7f1d1d")
BLUE = ("#d6e6fb", "#1e3a8a")
GREY = ("#e5e7eb", "#374151")
PURPLE = ("#e7dcfb", "#4c1d95")
NEUTRAL = ("#f1f5f9", "#334155")

PALETTE: dict[str, tuple[str, str]] = {
    "green": GREEN,
    "amber": AMBER,
    "red": RED,
    "blue": BLUE,
    "grey": GREY,
    "purple": PURPLE,
    "neutral": NEUTRAL,
}

COLOURS: dict[str, tuple[str, str]] = {
    # filings
    FilingStatus.VERIFIED: GREEN,
    FilingStatus.PARTIAL: AMBER,
    FilingStatus.MISMATCH: RED,
    FilingStatus.NEEDS_REVIEW: BLUE,
    FilingStatus.UNMATCHED_ENTITY: GREY,
    FilingStatus.NOT_APPLICABLE: GREY,
    # packets
    PacketStatus.RECEIVED: PURPLE,
    PacketStatus.SPLIT: PURPLE,
    PacketStatus.CLASSIFIED: PURPLE,
    PacketStatus.EXTRACTED: PURPLE,
    PacketStatus.RECONCILED: PURPLE,
    PacketStatus.ROUTED: GREEN,
    PacketStatus.FAILED: GREY,
    # entities and fields
    EntityStatus.MATCHED: GREEN,
    EntityStatus.UNMATCHED: GREY,
    FieldCheckStatus.MATCH: GREEN,
    FieldCheckStatus.NOT_IN_SEC: GREY,
    FieldCheckStatus.NOT_EXTRACTED: AMBER,
    # work queue
    Queue.AUTO_CLEARED: GREEN,
    Queue.REVIEW: BLUE,
    Decision.APPROVED: GREEN,
    Decision.REJECTED: RED,
    Decision.CORRECTED: AMBER,
    # pipeline events
    EventStatus.STARTED: BLUE,
    EventStatus.OK: GREEN,
    EventStatus.FAILED: GREY,
    EventStatus.HEARTBEAT: BLUE,
    # categories
    Statement.INCOME: NEUTRAL,
    Statement.BALANCE: NEUTRAL,
    Statement.CASH_FLOW: NEUTRAL,
    ExtractionMethod.RULES: NEUTRAL,
    ExtractionMethod.LLM: NEUTRAL,
    ExtractionMethod.HUMAN: AMBER,
    EmailSource.IMAP: NEUTRAL,
    EmailSource.EML: NEUTRAL,
}
COLOURS = {str(key): value for key, value in COLOURS.items()}

# Categorical colours for documents inside a packet (thumbnail borders, legend).
DOC_COLOURS = ("#2563eb", "#ea580c", "#16a34a", "#9333ea", "#db2777", "#0891b2", "#ca8a04", "#64748b")


def colours(value: Any) -> tuple[str, str]:
    """(background, text) for a status value; neutral for anything unknown or empty."""
    if value is None:
        return NEUTRAL
    return COLOURS.get(str(value), NEUTRAL)


def doc_colour(doc_index: int) -> str:
    return DOC_COLOURS[(doc_index - 1) % len(DOC_COLOURS)]


def badge_html(label: str, palette: str = "neutral") -> str:
    background, text = PALETTE[palette]
    return _span(label, background, text)


def swatch_html(label: str, colour: str) -> str:
    """A solid chip in a document colour, with white text."""
    return _span(label, colour, "#ffffff")


def chip_html(value: Any, label: str | None = None) -> str:
    """A rounded chip for a status value (label defaults to the value)."""
    background, text = colours(value)
    return _span(label if label is not None else str(value), background, text)


def _span(label: str, background: str, text: str) -> str:
    return (
        f'<span style="background:{background};color:{text};padding:2px 10px;border-radius:999px;'
        f'font-size:0.8rem;font-weight:600;white-space:nowrap">{escape(label)}</span>'
    )


def chip(value: Any, label: str | None = None) -> None:
    st.markdown(chip_html(value, label), unsafe_allow_html=True)


def cell_css(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return ""
    background, text = colours(value)
    return f"background-color: {background}; color: {text}; font-weight: 600"


def style_status(df: pd.DataFrame, columns: Sequence[str]) -> Styler:
    """A Styler colouring the given status columns (missing columns are ignored)."""
    subset = [c for c in columns if c in df.columns]
    styler = df.style
    if subset:
        styler = styler.map(cell_css, subset=subset)
    return styler
