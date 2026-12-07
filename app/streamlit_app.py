"""Streamlit entry point using st.navigation.  Run: streamlit run app/streamlit_app.py

Database: QUORUM_UI_DB if set, else settings.paths.db_path.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components import use_repo_src

use_repo_src()  # always this checkout's src/, even when another worktree is installed in editable mode

import streamlit as st
from components.db import session, ui_db_path
from components.status_chips import badge_html

from quorum.db.queries import has_demo_data

st.set_page_config(page_title="Quorum", layout="wide")

pages = [
    st.Page("pages/inbox.py", title="Live Inbox", icon=":material/inbox:", default=True),
    st.Page("pages/packets.py", title="Packet Explorer", icon=":material/folder_open:"),
    st.Page("pages/verification.py", title="Verification", icon=":material/fact_check:"),
    st.Page("pages/queue.py", title="Work Queue", icon=":material/assignment_ind:"),
    st.Page("pages/metrics.py", title="Metrics", icon=":material/monitoring:"),
    st.Page("pages/control.py", title="Control", icon=":material/tune:"),
]
navigation = st.navigation(pages)

db_path = ui_db_path()
with st.sidebar:
    st.caption(f"Database: {db_path.name}")
    if db_path.is_file():
        with session() as db:
            if has_demo_data(db):
                st.markdown(badge_html("Demo data", "amber"), unsafe_allow_html=True)

navigation.run()
