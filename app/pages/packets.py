"""Packet Explorer: pages coloured by predicted document, documents, downloads and the pipeline timeline."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from components.db import data_file, session
from components.fmt import local_times
from components.pdf_view import bordered_thumb, pdf_bytes, thumbnail_png
from components.status_chips import chip_html, colours, doc_colour, style_status, swatch_html

from quorum.db import queries

MAX_THUMBS = 120
THUMBS_PER_ROW = 12

st.title("Packet Explorer")

with session() as db:
    packets = queries.packet_list(db)
if packets.empty:
    st.info("No packets yet.")
    st.stop()

labels = {
    row.packet_id: f"#{row.packet_id} · {row.attachment} · {row.status}" for row in packets.itertuples()
}
packet_id = st.selectbox("Packet", list(labels), format_func=labels.get)

with session() as db:
    detail = queries.packet_detail(db, packet_id)
    documents = queries.documents_for_packet(db, packet_id)
    timeline = queries.pipeline_timeline(db, packet_id)
if detail is None:
    st.warning("Packet not found.")
    st.stop()

st.markdown(
    f"{chip_html(detail['status'])} &nbsp; {detail['attachment']} · {detail['page_count']} pages · "
    f"{len(documents)} documents · from {detail['sender']}",
    unsafe_allow_html=True,
)
if detail["error"]:
    st.error(detail["error"])

# ---- pages, coloured by document
st.subheader("Pages")
packet_path = data_file(detail["path"])
if packet_path is not None:
    owner: dict[int, int] = {}
    for doc in documents.itertuples():
        for page in range(doc.start_page, doc.end_page + 1):
            owner[page] = doc.doc_index
    if not documents.empty:
        legend = " ".join(
            swatch_html(f"{doc.doc_index}. {doc.doc_type or 'unclassified'}", doc_colour(doc.doc_index))
            for doc in documents.itertuples()
        )
        st.markdown(legend, unsafe_allow_html=True)
    shown = min(detail["page_count"], MAX_THUMBS)
    for start in range(1, shown + 1, THUMBS_PER_ROW):
        columns = st.columns(THUMBS_PER_ROW)
        for column, page in zip(columns, range(start, min(start + THUMBS_PER_ROW, shown + 1)), strict=False):
            colour = doc_colour(owner[page]) if page in owner else "#d1d5db"
            column.image(bordered_thumb(thumbnail_png(str(packet_path), page), colour), caption=str(page))
    if detail["page_count"] > shown:
        st.caption(f"First {shown} of {detail['page_count']} pages.")

# ---- documents
st.subheader("Documents")
if documents.empty:
    st.caption("Not split yet.")
else:
    table = documents.assign(
        pages=documents.start_page.astype(str) + "-" + documents.end_page.astype(str),
    )[["doc_index", "pages", "doc_type", "doc_type_conf", "needs_review", "ticker", "filing_status"]]
    st.dataframe(
        style_status(table, ["filing_status"]),
        hide_index=True,
        column_config={
            "doc_index": "#",
            "pages": "Pages",
            "doc_type": "Type",
            "doc_type_conf": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
            "needs_review": "Review",
            "ticker": "Ticker",
            "filing_status": "Status",
        },
    )
    columns = st.columns(4)
    for position, doc in enumerate(documents.itertuples()):
        path = data_file(doc.path)
        if path is None:
            continue
        columns[position % 4].download_button(
            f"{doc.doc_index}. {doc.doc_type or 'document'}",
            data=pdf_bytes(str(path)),
            file_name=f"packet{packet_id}_doc{doc.doc_index}_{doc.doc_type or 'document'}.pdf",
            mime="application/pdf",
            key=f"download_{doc.document_id}",
            icon=":material/download:",
        )

# ---- pipeline timeline
st.subheader("Pipeline")
if timeline.empty:
    st.caption("No events.")
else:
    finished = timeline[timeline.duration_ms.notna()]
    if not finished.empty:
        figure = go.Figure(
            go.Bar(
                x=finished.duration_ms,
                y=finished.stage,
                orientation="h",
                marker_color=[colours(status)[1] for status in finished.status],
                text=[f"{ms:,.0f} ms" for ms in finished.duration_ms],
                textposition="auto",
            )
        )
        figure.update_layout(
            height=60 + 32 * len(finished),
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
            xaxis_title="ms",
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(figure)
    shown = local_times(timeline, ["created_at"])
    st.dataframe(
        style_status(shown, ["status"]),
        hide_index=True,
        column_config={
            "stage": "Stage",
            "status": "Status",
            "created_at": st.column_config.DatetimeColumn("At", format="HH:mm:ss"),
            "duration_ms": st.column_config.NumberColumn("ms", format="%d"),
            "message": "Message",
        },
    )
