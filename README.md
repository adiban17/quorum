# Quorum

An email-driven pipeline. It reads SEC filing packets from an inbox, splits them into documents, classifies
them, extracts financial fields, reconciles them against SEC XBRL data, and routes them to analysts.
The UI is Streamlit.

## Setup

```bash
pip install -r requirements.txt && playwright install chromium
cp .env.example .env   # then fill in real values
```

## Commands

| Task | Command |
| --- | --- |
| Lint and test | `ruff check . && pytest -q` |
| SEC sync | `python -m quorum.cli sec-sync` |
| Build dataset | `python -m quorum.cli build-dataset` |
| Send demo emails | `python -m quorum.cli send-emails --n 5 --mode eml --split test` |
| Ingest | `python -m quorum.cli ingest --source eml` (or `--source imap [--since-days N]`) |
| Worker | `python -m quorum.cli worker --source eml --interval 20` |
| Evaluate | `python -m quorum.cli eval` |
| UI | `streamlit run app/streamlit_app.py` |
