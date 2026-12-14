"""Control: send demo emails, run the pipeline once, watch the worker, reset the demo database."""

from __future__ import annotations

import os

import streamlit as st
from components.db import UI_DB_ENV, dispose_engine, get_engine, session, settings_or_stop, ui_db_path
from components.fmt import age
from components.pipeline import find_run_once
from components.status_chips import badge_html

from quorum.config import ConfigError
from quorum.db import queries
from quorum.demo.seed import DemoSeedError, build_demo_db
from quorum.simulator.files import DatasetError
from quorum.simulator.mailer import MODE_EML, MODE_SMTP, send_emails

HEARTBEAT_FRESH_SECONDS = 60

st.title("Control")
settings = settings_or_stop()

# ---- demo emails
st.subheader("Send demo emails")
count_col, mode_col = st.columns(2)
count = count_col.number_input("Emails", min_value=1, max_value=50, value=5, step=1)
mode = mode_col.radio("Mode", [MODE_EML, MODE_SMTP], horizontal=True, help="eml writes files; smtp sends mail")
if st.button("Send", icon=":material/send:"):
    try:
        with st.spinner("Sending..."):
            result = send_emails(settings, int(count), mode)
    except (ConfigError, DatasetError, ValueError) as exc:
        st.error(str(exc))
    else:
        if result.error:
            st.error(f"Stopped after {result.sent}: {result.error}")
        elif result.sent:
            st.success(f"{result.sent} sent ({result.already_sent} of {result.matching} were already sent).")
        else:
            st.info("Every packet has already been sent in this mode.")

# ---- pipeline
st.subheader("Pipeline")
if st.button("Process now", icon=":material/play_arrow:"):
    run_once = find_run_once()
    if run_once is None:
        st.info("Pipeline not built yet.")
    else:
        try:
            with st.spinner("Processing..."):
                outcome = run_once(engine=get_engine())  # the database this page shows
        except Exception as exc:  # noqa: BLE001 - any pipeline failure is shown, not raised
            st.error(f"{type(exc).__name__}: {exc}")
        else:
            st.success(f"Done: {outcome}" if outcome is not None else "Done.")

with session() as db:
    heartbeat = queries.worker_heartbeat(db)
seconds = heartbeat["age_seconds"]
fresh = seconds is not None and seconds < HEARTBEAT_FRESH_SECONDS
st.markdown(
    f"Worker {badge_html('alive' if fresh else 'quiet', 'green' if fresh else 'grey')} &nbsp; "
    f"last heartbeat {age(seconds)}" + (f" · {heartbeat['message']}" if heartbeat["message"] else ""),
    unsafe_allow_html=True,
)

# ---- demo database
st.subheader("Demo database")
db_path = ui_db_path()
with session() as db:
    demo = bool(os.environ.get(UI_DB_ENV, "").strip()) and queries.is_demo_db(db)
if not demo:
    st.caption(f"Reset is only available when {UI_DB_ENV} points at a demo database.")
else:
    confirm = st.checkbox(f"Delete and rebuild {db_path.name}")
    if st.button("Reset demo DB", disabled=not confirm, icon=":material/restart_alt:"):
        dispose_engine()
        st.cache_data.clear()
        try:
            with st.spinner("Rebuilding..."):
                result = build_demo_db(db_path, settings, reset=True)
        except (DemoSeedError, DatasetError) as exc:
            st.error(str(exc))
        else:
            st.success(f"Rebuilt: {result.packets} packets, {result.documents} documents.")
