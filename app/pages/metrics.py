"""Metrics: evaluation reports from reports/*.json, when they exist."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.db import settings_or_stop
from components.reports import MAX_BARS, REPORT_FILES, Report, load_report

st.title("Metrics")
reports_dir = settings_or_stop().project_root / "reports"


def show(report: Report) -> None:
    st.subheader(report.title)
    if report.status == "missing":
        st.caption(report.message)
        return
    if report.status == "error":
        st.warning(report.message)
        return
    numbers = report.numbers
    if numbers and len(numbers) <= MAX_BARS:
        figure = go.Figure(
            go.Bar(
                x=list(numbers.values()),
                y=list(numbers),
                orientation="h",
                text=[f"{v:,.3g}" for v in numbers.values()],
                textposition="auto",
            )
        )
        figure.update_layout(
            height=80 + 26 * len(numbers),
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(figure, key=f"chart_{report.name}")
    elif numbers:
        st.dataframe(pd.DataFrame({"metric": list(numbers), "value": list(numbers.values())}), hide_index=True)
    for name, rows in report.tables.items():
        st.caption(name)
        st.dataframe(pd.DataFrame(rows), hide_index=True)


for file_name in REPORT_FILES:
    try:
        show(load_report(reports_dir, file_name))
    except Exception as exc:  # noqa: BLE001 - a malformed report must never take the page down
        st.warning(f"Could not show {file_name}: {exc}")
