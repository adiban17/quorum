"""Live Inbox: KPIs and the latest emails, refreshed every 5 seconds."""

from __future__ import annotations

import streamlit as st
from components.db import session
from components.fmt import local_times
from components.status_chips import style_status

from quorum.db import queries

st.title("Live Inbox")


@st.fragment(run_every="5s")
def live() -> None:
    with session() as db:
        kpis = queries.kpis(db)
        emails = queries.latest_emails(db, limit=25)

    columns = st.columns(6)
    columns[0].metric("Emails today", kpis["emails_today"])
    columns[1].metric("Packets", kpis["packets"])
    columns[2].metric("Documents", kpis["documents"])
    pct = kpis["pct_verified"]
    columns[3].metric("Verified", "–" if pct is None else f"{pct:.0f}%")
    columns[4].metric("Needs review", kpis["needs_review"])
    columns[5].metric("Failed", kpis["failed"])

    st.subheader("Latest emails")
    if emails.empty:
        st.caption("No emails yet.")
        return
    shown = local_times(emails, ["received_at"])
    st.dataframe(
        style_status(shown, ["status"]),
        hide_index=True,
        column_config={
            "received_at": st.column_config.DatetimeColumn("Received", format="YYYY-MM-DD HH:mm"),
            "sender": "From",
            "subject": "Subject",
            "attachments": "Attachments",
            "packet_id": st.column_config.NumberColumn("Packet", format="%d"),
            "status": "Status",
            "documents": "Docs",
        },
    )


live()
