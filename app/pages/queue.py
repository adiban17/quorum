"""Work Queue: filter assignments and approve, reject or correct review items."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from components.db import load_analysts, session
from components.fmt import amount, local_times
from components.status_chips import style_status

from quorum.db import queries
from quorum.db.status import Decision, Queue

ALL = "All"

st.title("Work Queue")

analysts = load_analysts()
names = dict(zip(analysts.id, analysts.name, strict=True))

left, middle, right = st.columns(3)
analyst = left.selectbox(
    "Analyst", [ALL, *analysts.id], format_func=lambda a: a if a == ALL else f"{names[a]} ({a})"
)
queue_options = [ALL, *(q.value for q in Queue)]
queue = middle.selectbox("Queue", queue_options, index=queue_options.index(Queue.REVIEW.value))
decision_options = [ALL, queries.UNDECIDED, *(d.value for d in Decision)]
decision = right.selectbox(
    "Decision",
    decision_options,
    index=decision_options.index(queries.UNDECIDED),
    format_func=lambda d: "undecided" if d == queries.UNDECIDED else d,
)

with session() as db:
    items = queries.assignments(
        db,
        analyst_id=None if analyst == ALL else analyst,
        queue=None if queue == ALL else queue,
        decision=None if decision == ALL else decision,
    )
if items.empty:
    st.info("Nothing here.")
    st.stop()

shown = local_times(items, ["assigned_at"]).assign(
    analyst=[names.get(a, a) for a in items.analyst_id],
    reviewer=[names.get(r, r) if r else None for r in items.reviewer_id],
)[["assignment_id", "ticker", "doc_type", "filing_status", "analyst", "reviewer", "queue", "decision", "assigned_at", "note"]]
event = st.dataframe(
    style_status(shown, ["filing_status", "queue", "decision"]),
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="queue_table",
    column_config={
        "assignment_id": st.column_config.NumberColumn("#", format="%d"),
        "ticker": "Ticker",
        "doc_type": "Type",
        "filing_status": "Status",
        "analyst": "Analyst",
        "reviewer": "Reviewer",
        "queue": "Queue",
        "decision": "Decision",
        "assigned_at": st.column_config.DatetimeColumn("Assigned", format="YYYY-MM-DD HH:mm"),
        "note": "Note",
    },
)
rows = list(event.selection.rows) if event is not None else []
item = items.iloc[rows[0] if rows else 0]
assignment_id = int(item.assignment_id)
document_id = int(item.document_id)

st.subheader(f"#{assignment_id} · {item.ticker or 'unmatched'} {item.doc_type or ''}")
if not rows:
    st.caption("Select a row to work on another item.")
if item.queue != Queue.REVIEW.value:
    st.caption("Auto-cleared: nothing to do.")
    st.stop()
if pd.notna(item.decision) and item.decision:
    st.caption(f"Already {item.decision}" + (f": {item.note}" if item.note else "."))
    st.stop()

note = st.text_input("Note", key=f"note_{assignment_id}")
approve, reject = st.columns(2)
if approve.button("Approve", key=f"approve_{assignment_id}", icon=":material/check:"):
    with session() as db:
        queries.record_decision(db, assignment_id, Decision.APPROVED, note)
    st.toast(f"#{assignment_id} approved")
    st.rerun()
if reject.button("Reject", key=f"reject_{assignment_id}", icon=":material/close:"):
    with session() as db:
        queries.record_decision(db, assignment_id, Decision.REJECTED, note)
    st.toast(f"#{assignment_id} rejected")
    st.rerun()

with session() as db:
    detail = queries.verification_detail(db, document_id)
fields = detail["fields"] if detail is not None else pd.DataFrame()
with st.expander("Correct value", expanded=False):
    if fields.empty:
        st.caption("This document has no extracted fields.")
    else:
        field = st.selectbox("Field", fields.field.tolist(), key=f"field_{assignment_id}")
        current = fields[fields.field == field].iloc[0]
        st.caption(
            f"Extracted {amount(current.extracted, field)} · SEC {amount(current.sec_value, field)}"
        )
        start = current.extracted if pd.notna(current.extracted) else current.sec_value
        value = st.number_input(
            "Correct value",
            value=float(start) if pd.notna(start) else 0.0,
            format="%.2f",
            key=f"value_{assignment_id}_{field}",
        )
        if st.button("Save correction", key=f"correct_{assignment_id}", icon=":material/edit:"):
            with session() as db:
                queries.correct_value(db, document_id, field, value, note)
                queries.record_decision(db, assignment_id, Decision.CORRECTED, note)
            st.toast(f"#{assignment_id} corrected")
            st.rerun()
