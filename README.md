# Quorum

Quorum is an email-driven back-office pipeline for SEC filings. It reads filing packets (scanned-style PDFs that
bundle a 10-K or 10-Q with its exhibits, or a few unrelated documents) from an inbox, splits each packet into
documents, classifies them, extracts the headline financial fields from 10-Ks, reconciles those fields against
the SEC's own XBRL data, and routes every document to an analyst's queue. Analysts work the queue in a Streamlit
UI, and every round also writes an Excel workbook.

## The workflow it replaces

| Manual back office | Quorum |
| --- | --- |
| Someone watches a shared mailbox for filing packets | `ingest` polls a Gmail label over IMAP (or a folder of `.eml` files), saves attachments, unpacks zips, dedupes by sha256 |
| A clerk pages through each PDF and cuts it into documents | `split`: rules plus a pairwise page-boundary model |
| Each document is labelled (10-K, 10-Q, 8-K, EX-21, ...) | `classify`: TF-IDF + logistic regression over the first and last pages |
| Revenue, net income, EPS, total assets, cash and operating cash flow are keyed into Excel | `extract`: statement-page finder, table reader and row-label matching, with the page and bounding box of every number |
| A second person ticks the numbers off against the filing | `reconcile`: entity match to the SEC registry, filing match, field-by-field comparison with XBRL facts |
| A lead hands the work out by sector and load | `route`: sector analyst with the fewest open items; anything doubtful goes to the review queue |
| The spreadsheet is the deliverable | `reports/extractions.xlsx`, rewritten every worker round, plus the Streamlit queue for review, approval and correction |

## Architecture

```mermaid
flowchart LR
    gmail["Gmail label (IMAP)<br/>or .eml folder"] --> ingest
    subgraph pipeline["Worker: one transaction per stage"]
        ingest --> split --> classify --> extract --> reconcile --> route
    end
    sec[("SEC EDGAR<br/>registry, filings, XBRL facts")] -. sec-sync .-> db
    reconcile <--> db[("SQLite<br/>13 tables")]
    route --> db
    db --> ui["Streamlit UI<br/>Inbox, Packets, Verification,<br/>Queue, Metrics, Control"]
    db --> excel["Excel<br/>reports/extractions.xlsx"]
```

Every stage records its status, its output rows and a pipeline event in one transaction, so a failed stage marks
only that packet FAILED (with the stage and error), a killed worker resumes from the next stage, and
`reprocess --from-stage` re-runs any packet without duplicating rows. Each SEC request goes through one
rate-limited, disk-cached client; the UI never calls the SEC.

Code map: `src/quorum/` holds `ingest`, `split`, `classify`, `extract`, `reconcile`, `route` and `pipeline`
(orchestrator, worker), `sec` (EDGAR client and sync), `simulator` (dataset builder and mailer), `eval` (training
and evaluation, the only code allowed to read ground truth) and `db` (models, status enums, UI queries). The UI is
`app/`.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt && pip install -e .
```

```bash
playwright install chromium
```

Chromium is only needed to render the dataset (HTML filings to PDF); the pipeline and the UI do not use it.

Copy `.env.example` to `.env` and fill in the values. Keys:

| Key | Used for |
| --- | --- |
| `SEC_USER_AGENT` | Name and email the SEC requires on every request |
| `IMAP_HOST` | Mailbox the worker reads (`--source imap`) |
| `SMTP_HOST`, `SMTP_PORT` | Server `send-emails --mode smtp` sends through |
| `MAIL_USER`, `MAIL_APP_PASSWORD` | Mail login (an app password for Gmail) |
| `MAIL_TO` | Address the simulator sends packets to |
| `MAIL_LABEL` | Gmail label the worker reads |
| `LLM_PROVIDER`, `LLM_API_KEY` | Optional LLM fallback; `none` (the default) makes no LLM calls |

Settings that are not secrets (paths, thresholds, tolerances) live in `config/settings.yaml`; the 40-company
universe (8 per sector) is `config/companies.csv`, analysts are `config/analysts.csv`.

## Build the dataset, train and evaluate

The dataset is real SEC filings for the universe, rendered to PDF and assembled into packets with known page
boundaries. Companies are split into train and test before anything is built (2 test companies per sector).

| Step | Command |
| --- | --- |
| Sync the SEC registry, filings and XBRL facts | `python -m quorum.cli sec-sync` |
| Download, render and assemble packets | `python -m quorum.cli build-dataset` |
| Check the packets and the manifest | `python -m quorum.cli dataset-stats` |
| Train the splitter (5 company folds, ablation, method choice) | `python -m quorum.cli train-splitter` |
| Train the document classifier | `python -m quorum.cli train-classifier` |
| Extraction accuracy on train 10-Ks (the tuning set) | `python -m quorum.cli eval-extract --split train` |
| Explain splitter errors out of fold | `python -m quorum.cli diagnose-split --oof` |
| Test-set evaluation (run once, after the freeze) | `python -m quorum.cli eval-split`, `eval-classify`, `eval-extract --split test` |
| Collect everything into `docs/results.md` | `python -m quorum.cli results-summary` |

`split.method` in `config/settings.yaml` is set by hand from `train-splitter`'s out-of-fold recommendation
(pairwise).

## Run the pipeline and the UI

| Task | Command |
| --- | --- |
| Worker on a Gmail label | `python -m quorum.cli worker --source imap --interval 20` |
| Worker on the `.eml` outbox | `python -m quorum.cli worker --source eml --interval 20` |
| One round (ingest, process, Excel, heartbeat) | `python -m quorum.cli run-once --source eml` |
| Re-run a packet from a stage | `python -m quorum.cli reprocess --packet ID --from-stage extract` |
| Clear pipeline data (keeps SEC data) | `python -m quorum.cli reset-demo` |
| Excel export on demand | `python -m quorum.cli export-excel` |
| UI | `streamlit run app/streamlit_app.py` |

The first Ctrl+C stops the worker after the current packet; a second one stops it at once.

## Demo flow

1. Start clean: `python -m quorum.cli reset-demo --yes`.
2. Send a few test-split packets: `python -m quorum.cli send-emails --n 5 --mode eml --split test` writes them as
   `.eml` files (`--mode smtp` mails them to `MAIL_TO` for the Gmail path).
3. Process them: `python -m quorum.cli run-once --source eml`, or press "Process now" on the Control page, or
   leave the worker running.
4. Open the UI (`streamlit run app/streamlit_app.py`): Inbox shows the emails, Packets the split and the per-stage
   timeline, Verification each 10-K field next to its SEC value with the number boxed on the page, Queue the
   analyst assignments (approve, reject or correct), Metrics the evaluation reports, Control the worker heartbeat.
5. Open `reports/extractions.xlsx`.

For a UI walkthrough without running the pipeline, `python -m quorum.demo.seed --db data/demo/demo.db --reset`
builds a separate demo database (its own packets, every subject marked `[DEMO]`); open it with
`QUORUM_UI_DB=data/demo/demo.db streamlit run app/streamlit_app.py`.

## How the evaluation was kept honest

- **Company-level split.** Train and test are split by company, stratified by sector, before any packet is built,
  so no test company's filings, layouts or names are ever seen in training. `validate_manifest` fails the build
  if a company appears in both.
- **Ground truth is fenced off.** Only `quorum.eval` may read the packet manifest; a test
  (`tests/test_manifest_isolation.py`) fails if pipeline code reads it or imports `quorum.eval`.
- **Out-of-fold selection.** Every choice (splitter features, variant, thresholds, method; classifier C) was made
  on out-of-fold scores from 5 company folds, so no packet was scored by a model that saw its company. Bundles
  whose companies span folds were left out rather than leak.
- **Test run once.** The splitter was frozen after round 5, then the test set was evaluated once; nothing was
  changed in response. Extraction rules were tuned on train 10-Ks only. Earlier test-set looks are disclosed in
  `docs/decisions.md`.
- **A leak found and fixed.** Rendered exhibits carried the EDGAR SGML wrapper as a first line
  (`EX-21 4 nke-...htm`), which a real mailroom PDF would not have; it marked 1,013 of 1,343 document starts and
  flattered the splitter. It was found by error analysis, stripped at render time (`RENDER_VERSION` 2), every
  document was re-rendered and the packets rebuilt; a scan of the new output finds it on 0 of 31,197 pages, and
  training and evaluation refuse packets rendered before the fix.

## Results and decisions

- [docs/results.md](docs/results.md): out-of-fold and test numbers per stage, the pipeline run counts and known
  limitations, generated by `python -m quorum.cli results-summary`.
- [docs/decisions.md](docs/decisions.md): every design decision, with the evidence behind it.

## Development

```bash
ruff check . && pytest -q
```

Browser tests (`@pytest.mark.browser`) are skipped when Playwright's Chromium is not installed. CI runs the same
checks on every push and pull request (`.github/workflows/ci.yml`).
