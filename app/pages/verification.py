"""Verification: a 10-K's extracted fields against SEC XBRL, with the page each value came from."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from components.db import data_file, session
from components.fmt import amount, percent
from components.pdf_view import page_image
from components.status_chips import chip_html, style_status

from quorum.db import queries

st.title("Verification")

with session() as db:
    tenks = queries.tenk_documents(db)
if tenks.empty:
    st.info("No 10-K documents yet.")
    st.stop()


def _label(document_id: int) -> str:
    row = tenks[tenks.document_id == document_id].iloc[0]
    ticker = row.ticker or "unmatched"
    period = f" · {row.report_date}" if pd.notna(row.report_date) else ""
    status = f" · {row.filing_status}" if row.filing_status else " · not reconciled"
    return f"{ticker}{period}{status} (doc {document_id})"


document_id = st.selectbox("10-K document", tenks.document_id.tolist(), format_func=_label)
with session() as db:
    detail = queries.verification_detail(db, document_id)
if detail is None:
    st.warning("Document not found.")
    st.stop()

company, recon, fields = detail["company"], detail["reconciliation"], detail["fields"]

# ---- company card
with st.container(border=True):
    if company is None:
        st.subheader("Company not matched")
        if recon is not None and recon["reason"]:
            st.caption(recon["reason"])
    else:
        left, right = st.columns([3, 1])
        left.subheader(company["name"])
        left.caption(
            f"CIK {company['cik']} · {company['ticker']} · {company['sector'] or 'no sector'} · "
            f"{company['form'] or ''} {company['accession']} · period {company['report_date'] or '–'}"
        )
        if company["filing_index_url"]:
            right.link_button("SEC filing index", company["filing_index_url"], icon=":material/open_in_new:")
    if recon is None:
        st.caption("Not reconciled yet.")
    else:
        st.markdown(
            f"Filing {chip_html(recon['filing_status'])} &nbsp; Entity {chip_html(recon['entity_status'])}",
            unsafe_allow_html=True,
        )

# ---- fields
st.subheader("Fields")
if fields.empty:
    st.caption("No fields extracted yet.")
    st.stop()

table = pd.DataFrame(
    {
        "Field": fields.field,
        "Extracted": [amount(v, f) for v, f in zip(fields.extracted, fields.field, strict=True)],
        "SEC value": [amount(v, f) for v, f in zip(fields.sec_value, fields.field, strict=True)],
        "Diff %": [percent(v) for v in fields.diff_pct],
        "Status": fields.status,
        "Method": fields.method,
    }
)
event = st.dataframe(
    style_status(table, ["Status", "Method"]),
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="verification_fields",
)

selected = list(event.selection.rows) if event is not None else []
located = [i for i, page in enumerate(fields.page_no) if pd.notna(page)]
if selected:
    index = selected[0]
elif located:
    index = located[0]
    st.caption("Select a row to see where that value was found.")
else:
    st.caption("No page recorded for any field.")
    st.stop()

row = fields.iloc[index]
doc_path = data_file(detail["document"]["path"])
if pd.isna(row.page_no):
    st.info(f"No page recorded for {row.field}.")
elif doc_path is not None:
    bbox = row.bbox if isinstance(row.bbox, list) else None
    page_no = int(row.page_no)
    note = f" · printed as {row.raw_text}" if row.raw_text and row.method != "human" else ""
    st.image(
        page_image(doc_path, page_no, bbox=bbox),
        caption=f"{row.field} · page {page_no}{note}" + ("" if bbox else " · no box"),
    )
