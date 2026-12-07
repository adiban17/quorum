"""Every status value has one colour, the same everywhere."""

from __future__ import annotations

import inspect
from enum import StrEnum

import pandas as pd
import pytest

from demo_support import app_import
from quorum.db import status as status_module

components = app_import("components.status_chips")


def _all_members() -> list[StrEnum]:
    enums = [
        obj
        for _, obj in inspect.getmembers(status_module, inspect.isclass)
        if issubclass(obj, StrEnum) and obj is not StrEnum
    ]
    assert len(enums) == 10
    return [member for enum in enums for member in enum]


@pytest.mark.parametrize("member", _all_members(), ids=lambda m: f"{type(m).__name__}.{m.name}")
def test_every_enum_value_has_a_colour(member: StrEnum) -> None:
    assert member.value in components.COLOURS


def test_spec_colours() -> None:
    c = components
    assert c.colours("VERIFIED") == c.GREEN
    assert c.colours("PARTIAL") == c.AMBER
    assert c.colours("MISMATCH") == c.RED
    assert c.colours("NEEDS_REVIEW") == c.BLUE
    assert c.colours("UNMATCHED_ENTITY") == c.colours("FAILED") == c.GREY
    assert c.colours(None) == c.colours("something else") == c.NEUTRAL


def test_chip_html_escapes_and_colours() -> None:
    html = components.chip_html("MISMATCH", "<b>x</b>")
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert components.RED[0] in html
    assert components.swatch_html("1. 10-K", "#2563eb").count("#2563eb") == 1
    assert components.PALETTE["amber"][0] in components.badge_html("Demo data", "amber")


def test_doc_colour_cycles() -> None:
    n = len(components.DOC_COLOURS)
    assert components.doc_colour(1) == components.doc_colour(n + 1) != components.doc_colour(2)


def test_style_status_colours_only_given_columns() -> None:
    df = pd.DataFrame({"status": ["VERIFIED", None], "other": ["MISMATCH", "x"]})
    html = components.style_status(df, ["status", "missing"]).to_html()
    assert components.GREEN[0] in html
    assert components.RED[0] not in html
    assert components.cell_css(None) == components.cell_css(float("nan")) == ""
