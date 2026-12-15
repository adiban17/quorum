# Quorum design decisions

## Decisions
- xbrl_facts uniqueness is a unique index on (cik, concept, unit, COALESCE(start, ''), end, accn), because
  SQLite treats NULLs as distinct and instant facts have start = NULL. sync_facts (phase 1, slice 4) must
  delete all xbrl_facts rows for a CIK and re-insert them in one transaction, never ON CONFLICT against
  that expression index. The unique index is only a safety net.
- SEC retries: settings.sec.retries counts retries after the first attempt (retries: 3 = up to 4 requests).
  429, 5xx, connection errors and timeouts are retried with 1s/2s/4s backoff. A numeric Retry-After (seconds)
  on 429/503 replaces the backoff, capped at 60s. 403 fails at once (bad SEC_USER_AGENT); other 4xx never retry.
- SEC rate limit is process-wide: one module-level min-interval RateLimiter in quorum.sec.client is shared by
  every SecClient (injectable for tests), so extra clients cannot raise the request rate.
- SEC disk cache: one file per URL and method, sha1(url) + .json (get_json), .txt (get_text) or .bin
  (get_bytes). get_bytes keeps the raw response bytes. get_text decodes with the Content-Type charset, else
  utf-8 with errors="replace", and caches the decoded text as utf-8. 'archive' never expires; failed
  responses are never cached.
- SEC write functions (load_registry, mark_universe, sync_submissions) take a Session, flush and never
  commit; the caller's get_session() commits or rolls back the whole sync as one unit.
- Bulk upserts go through quorum.db.repo.upsert_rows: SQLite INSERT ... ON CONFLICT DO UPDATE in chunks of
  500 rows, so the ~10,000-company registry stays under SQLite's bound-variable limit.
- Registry: companies.ticker holds the first ticker listed per CIK; load_registry also returns a ticker -> cik
  map of every ticker in company_tickers.json. Re-loading updates ticker/name only (never sic, sector,
  in_universe).
- Universe: mark_universe resolves config/companies.csv tickers through the full ticker map (banks may list a
  preferred share such as BAC-PB first), validates everything before writing, then resets in_universe/sector
  on all companies and marks the CSV ones, setting companies.ticker to the CSV ticker. The CSV path is
  settings.paths.companies_csv.
- Submissions overflow: if filings.recent has fewer than 2 10-Ks or fewer than 2 10-Qs (exact forms,
  counted before the keep_forms filter), fetch filings.files pages in order until both counts reach 3 or the
  pages run out. Empty reportDate / sic / sicDescription / fiscalYearEnd become NULL.
- Filing document index: list_documents reads <accession>-index-headers.html (kind=archive). The page holds
  HTML-escaped SGML, so parse_index_headers runs html.unescape, then regex over each <DOCUMENT> block, only
  the part before <TEXT> (the hrefs there can differ from FILENAME). Every value is stripped (trailing spaces,
  \r) and TYPE is upper-cased; missing DESCRIPTION or non-numeric SEQUENCE become None; blocks without TYPE
  or FILENAME are skipped with a warning; a page with no <DOCUMENT> blocks raises FilingIndexError.
- XBRL facts scope: only facts.us-gaap concepts listed in config/field_concepts.yaml
  (settings.paths.field_concepts), every unit kept (per-field unit filtering is Phase 6). Rows repeating the
  unique key inside one companyfacts file are dropped, first wins.
- sync_facts safety: the company's xbrl_facts are deleted and re-inserted (plain INSERT, chunks of 500) only
  after the response is fetched and parses to at least one row. Zero rows logs a WARNING and returns
  facts_written=0 with existing rows kept; a failed fetch raises before anything is deleted.
- Logging: setup_logging writes INFO+ from everything to a rotating logs/quorum.log (5 MB x 5,
  settings.paths.logs_dir), including every SEC GET. The console shows INFO only from quorum.cli (progress
  and summary) plus WARNING+ from everything else. Calling it again replaces its own handlers.
- CLI logger: cli.py uses logging.getLogger("quorum.cli"), never __name__, because under
  python -m quorum.cli the module is __main__ and the console filter would drop every INFO line.
  Progress callbacks log through the same logger. tests/test_cli.py runs the CLI as a real subprocess.
- QUORUM_PROJECT_ROOT (optional env var): when set, get_settings() reads .env and config/settings.yaml
  from that directory and resolves relative paths under it. Used by subprocess CLI tests.
- sec-sync transactions: load_registry + mark_universe commit together first; then per company,
  sync_submissions and sync_facts each run in their own transaction and both always run. Any Exception in a
  step is logged with traceback, recorded as (ticker, step, message) and the run continues; Ctrl-C stops it.
- sec-sync --only TICKER...: still refreshes the registry and universe; tickers outside the universe are an
  error before any company is synced. The summary always counts over the whole universe in the database.
- CLI exit codes: 0 all companies synced, 1 at least one company step failed, 2 config or universe error.
- Schema: all 13 tables (companies, sec_filings, xbrl_facts, emails, attachments, packets, documents,
  statement_pages, extractions, reconciliations, field_checks, assignments, pipeline_events) are defined up front
  in quorum.db.models, with ORM relationships both ways. Later phases and the UI do not change db/models.py;
  ask first if one must.
- Status values live in quorum.db.status (StrEnum: PacketStatus, Statement, ExtractionMethod, EntityStatus,
  FilingStatus, FieldCheckStatus, Queue, Decision, EventStatus, EmailSource) and are used everywhere: pipeline,
  UI and tests, never bare strings. Each is stored as its value in a VARCHAR column with a named CHECK
  (ck_<table>_<column>) listing the allowed values, and loads back as the enum member.
- Re-runnable stages: every FK is ON DELETE CASCADE (documents.parent_document_id is ON DELETE SET NULL), so a
  stage re-runs by deleting its own rows for a packet or document and rewriting them. One-to-many
  relationships use passive_deletes so the database does the deleting (needs PRAGMA foreign_keys=ON, set in
  make_engine). Heartbeat pipeline_events have packet_id NULL.
- attachments.sha256 is unique: an identical file seen again is a duplicate that ingest must skip. One packet
  per attachment, one reconciliation per document.
- reconciliations.matched_cik / matched_accession are plain strings, not FKs, so SEC re-syncs never cascade
  into them. extractions.bbox is JSON [x0, y0, x1, y1] (SQL NULL when absent). Free-text columns:
  split_method, doc_type, field, stage, current_stage.
- Dataset filing selection (simulator.download.select_filings): exact forms only. The newest
  dataset.tenk_per_company "10-K" and tenq_per_company "10-Q" by report_date desc (NULLs last, then
  filing_date, accession). 8-K: walk the 10 newest by filing_date and keep the first eightk_per_company whose
  document index has a type starting "EX-99.1"; a failed index fetch/parse skips that 8-K and still counts.
- Dataset download: keep the main document (type equals the form) plus exhibits whose base type
  (EX-31.1 -> EX-31) is in dataset.exhibit_types, only .htm/.html/.txt/.pdf. Files go to
  raw_html_dir/<accession>/<seq:03d>_<TYPE>_<filename> (missing sequence = 000), written atomically; a
  non-empty file already on disk is never fetched again.
- No main document: a filing with no supported document whose type equals its form is skipped whole (no
  downloads, no catalog lines) and recorded as a failure "no main document". Any other per-filing error is
  logged and recorded, and the run continues.
- Catalog: raw_html_dir/catalog.jsonl, one line per document, sorted (ticker, accession, sequence), path
  relative to raw_html_dir, failed filings left out. Without only it is rewritten whole each run.
- Download only: unknown tickers raise UniverseError before any SEC request. With only, the existing
  catalog is read first (a bad line raises before anything is written), those tickers' lines are replaced,
  every other ticker's lines are kept, and the result is re-sorted.
- Manifest isolation: packets.py writes manifest.jsonl (ground truth) and packets.jsonl (the same minus docs).
  The mailer reads only packets.jsonl; validate_manifest takes in-memory entries; dataset-stats lives in
  quorum.eval.dataset_stats, the only reader of manifest.jsonl. packets_dir also holds splits.jsonl and
  sent_log.jsonl.
- Render: rendered.jsonl (pdf_dir) = catalog fields + pdf_path (relative to pdf_dir), page_count, status
  (ok | skipped_too_long | failed), error, render_version; full rewrite without --only, merged with it
  (unknown ticker = UniverseError; other tickers' lines and versions are kept). PDFs go to
  pdf_dir/<accession>/<seq:03d>_<TYPE>.pdf, written atomically. The existing rendered.jsonl is always read
  first (a bad line raises before any work); a PDF on disk that opens with >= 1 page is reused only if its
  previous row has render_version == RENDER_VERSION, else it is rendered again; failed rows are retried.
  Exhibits over max_exhibit_pages are skipped_too_long (PDF kept on disk); main documents never are. One failed
  document never stops the run; a browser that cannot start does.
- EDGAR wrapper strip (RENDER_VERSION 2): before an .htm/.html/.txt is rendered, strip_edgar_wrapper removes
  the leading <DOCUMENT>, <TYPE>, <SEQUENCE>, <FILENAME>, <DESCRIPTION> (each with its inline value, up to the
  line end or a "<") and <TEXT> (with the one line break after it) tags, case-insensitive, after an optional
  BOM, then the closing </TEXT> / </DOCUMENT> at the very end. Nothing else changes; a file that does not
  start with these tags is rendered byte-identical. A stripped HTML file is written under its own name to a
  temporary folder owned by the browser (removed on close) and loaded from there; raw_html is never modified.
  Rows written before version 2 lack render_version; readers take it as an optional field (None).
- render_version guards: manifest.jsonl and packets.jsonl rows carry render_version (the version of all
  their documents). build_packets raises DatasetError (exit 2) if any status-ok rendered row is not at
  RENDER_VERSION, and always regenerates every packet PDF (old pkt_*.pdf are deleted first; no packet row or
  PDF from an earlier build is kept). validate_manifest reports packets at another render_version
  (build-dataset and dataset-stats exit 1); quorum.eval.split_data.load_split_packets raises DatasetError on
  them, so train-splitter, eval-split and diagnose-split never run on leaky packets; send-emails refuses
  packets.jsonl rows at an older or missing version.
- Render browser: Chromium started lazily (only when an .htm/.html/.txt needs rendering), one context with
  JavaScript off and context.route aborting every non-file:// request. The page is replaced after any
  render error (timeout, crash) and after every 100 browser renders. Progress goes through a callback the
  CLI logs every 25 docs.
- Browser tests are marked @pytest.mark.browser and skipped (reason names `playwright install chromium`)
  when Playwright's Chromium is not installed.
- Split: company level from every rendered.jsonl row. Per sector (sorted; missing = "Unknown"), shuffle the
  sorted tickers with Random(seed); the first test_companies_per_sector are test, the rest train.
- Packets: always rebuilt from rendered.jsonl status ok with one Random(seed). FULL per 10-K/10-Q filing in
  (ticker, accession) order, main then exhibits by sequence; skipped if the main is not ok. BUNDLE draws
  from 10-Q mains, 8-K mains, EX-99.1* and EX-21; SINGLE from 8-K mains, EX-99.1* and EX-21. No document is
  used twice across BUNDLE and SINGLE. Each bundle/single picks its split weighted by remaining
  candidates; a bundle takes one doc from each of 2-3 distinct companies of that split, shuffled.
- Packet files: merged with insert_pdf and saved garbage=3, deflate=True, no_new_id=True (no random trailer
  /ID, so the same inputs give the same sha256). Packets over max_packet_mb are dropped with a warning
  before an id is assigned, so ids pkt_0001... have no gaps (FULL, then BUNDLE, then SINGLE). size_mb is
  MiB. Attachment names come only from docs_YYYY_MM_DD.pdf, scanNNNN.pdf, "Q<n> pack.pdf",
  filings_batch_<n>.pdf.
- validate_manifest: ranges contiguous from page 1, non-overlapping, ending at page_count; file exists with
  matching page count and sha256; no company in more than one split. Errors make build-dataset and
  dataset-stats exit 1.
- send-emails: a packet counts as sent when sent_log.jsonl has its (packet_id, sha256, mode). The filtered
  packets (sorted by packet_id) are shuffled with Random(f"{seed}:send:{mode}") and the first n unsent are
  chosen, so small batches mix kinds and walk one stable order. Every PDF's sha256 is checked before any
  email goes out. Noise draws (png, txt, zip) use Random(f"{seed}:{packet_id}"); zip puts the PDF in
  <stem>.zip under its attachment name. SMTP: one STARTTLS+login connection per mail.batch_size emails,
  mail.pause_seconds between emails; an SMTP error stops the run (exit 1), with sent emails kept in the
  log. sent_log lines are appended and fsynced per email; the password is only passed to login().
- build-dataset --only applies to download and render; the packets step always rebuilds from everything.
  Exit codes: 2 for ConfigError / UniverseError / DatasetError (an earlier step's output is missing),
  1 for download failures, failed renders, manifest problems or an SMTP error, otherwise 0.
- Datetimes are stored as UTC: SQLite's DateTime keeps the wall time and drops the offset, so writers pass
  UTC-aware values and readers treat naive values as UTC.
- UI queries (quorum.db.queries): read-only functions take a Session and return plain dicts or DataFrames, never
  ORM objects; enum columns come back as their values, datetimes as UTC-aware. The two Work Queue writers
  (record_decision, correct_value) flush and never commit. kpis().emails_today counts the system-local calendar
  day (not the UTC day); pct_verified = VERIFIED / reconciliations that are not NOT_APPLICABLE; needs_review =
  undecided REVIEW assignments. assignments(decision="none") selects undecided rows.
- correct_value inserts an ExtractionMethod.HUMAN extraction (note in raw_text, page_no/bbox copied from the
  field's newest extraction, confidence 1.0) and never rewrites field_checks; a field's status changes only when
  the document is reconciled again. verification_detail shows the newest extraction's value next to the field
  check's status.
- Page numbers: documents.start_page/end_page are 1-based in the packet; statement_pages.page_no and
  extractions.page_no are 1-based within documents.path; extractions.bbox is [x0, y0, x1, y1] in PDF points.
- Demo seed (python -m quorum.demo.seed --db PATH [--reset] [--packets 25] [--source-db PATH]): demo seed builds
  its own packets in data/demo/; it never reuses evaluation packets or their ground truth. It reads only
  rendered.jsonl (status ok), never manifest.jsonl, packets.jsonl or data/packets/*. It copies universe
  companies, sec_filings and xbrl_facts from the real DB opened read-only (mode=ro). Packets go to
  data/demo/packets/demo_NNNN.pdf, headers-only emails to data/demo/eml/; documents.path is the rendered doc PDF.
  Every email subject starts with "[DEMO]". Default 25 packets: 14 FULL 10-K (round-robin over sectors), 3 FULL
  10-Q, 5 bundles, 3 singles; 20 ROUTED, 3 FAILED, 1 EXTRACTED, 1 CLASSIFIED. Field checks use the real XBRL
  values (3 MISMATCH at x1.037, 2 NOT_EXTRACTED); bboxes come from searching the real page text. Every seeded
  extraction is RULES (LLM_PROVIDER=none in the real pipeline, so no LLM rows); HUMAN rows come only from the
  seeded CORRECTED decision and from corrections. Assignments go to config/analysts.csv (project_root) by
  company sector, least loaded first, unmatched to General. An existing DB needs --reset; --reset refuses the
  source DB and any DB holding a non-[DEMO] email. Exit codes: 0 ok, 2 DemoSeedError/ConfigError/DatasetError.
- UI database: QUORUM_UI_DB if set, else settings.paths.db_path; one engine per path in st.cache_resource; a
  missing file stops the page (never creates an empty DB). A demo DB is one whose emails all start with
  "[DEMO]"; the sidebar shows "Demo data" if any do, and Control offers a reset only when QUORUM_UI_DB is set
  and points at a demo DB.
- UI imports: streamlit_app.py and app/components always put this checkout's src/ at sys.path[0] (the venv has
  another worktree installed in editable mode); tests import app modules through tests/demo_support.app_import.
- Status colours (app/components/status_chips.COLOURS, keyed by value): green VERIFIED/MATCH/MATCHED/ROUTED/ok/
  approved/auto_cleared, amber PARTIAL/NOT_EXTRACTED/corrected/human, red MISMATCH/rejected, blue NEEDS_REVIEW/
  review/started/heartbeat, grey UNMATCHED_ENTITY/UNMATCHED/NOT_APPLICABLE/NOT_IN_SEC/FAILED/failed, purple
  in-progress packet statuses, neutral for statements, extraction methods and email sources.
- Metrics page reads settings.project_root/reports/{split_eval,classify_eval,extract_eval,metrics}.json; a missing
  file shows "Not generated yet.", a malformed one a warning. Control's "Process now" calls
  quorum.pipeline.orchestrator.run_once(engine=<the UI's engine>) when it exists (so it processes the database
  the page shows, QUORUM_UI_DB included), else shows "Pipeline not built yet."
- Stored file paths: every path written to the database is a POSIX string relative to settings.paths.data_dir
  (e.g. inbox/12/1_scan0001.pdf). quorum.paths.to_data_rel writes them and resolve_data_path opens them; it
  raises DataPathError for an absolute value or one that resolves outside data_dir. Every phase (ingest now,
  split later, the UI's demo seed) uses these two helpers. paths.inbox_dir must be inside data_dir (else
  ConfigError). write_atomic lives in quorum.fileio, shared by the simulator and the pipeline.
- Mail sources (quorum.ingest.sources): RawEmail(uid, raw, source); the MailSource protocol (not named
  EmailSource, which is the status enum) has fetch_new(known=None) and mark_done(raw_email), called only after
  the email's transaction commits. ImapSource logs in with MAIL_USER / MAIL_APP_PASSWORD (never logged), selects
  '"' + mail_label + '"' read-only, runs UID SEARCH SINCE <today - since_days> (DD-Mon-YYYY, English months;
  ingest --since-days overrides), and only ever fetches with BODY.PEEK, so nothing is marked read. When known
  is given, each UID first gets BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)] and is skipped if known(message_id);
  only the rest (and any email without a Message-ID header) get BODY.PEEK[]. run_ingest passes a known() that
  checks the emails table. ImapSource.mark_done does nothing. EmlFolderSource ignores known, reads sorted *.eml
  in eml_outbox_dir and mark_done moves the file into eml_outbox_dir/done/.
- ingest_email: parsed with email.policy.default. Message-ID is the stripped header, else
  "<sha256(raw)@quorum.local>"; an existing Message-ID skips the whole email (duplicate; mark_done still
  runs). received_at is the Date header (naive = UTC), else now UTC; missing sender/subject are "". The raw
  bytes go to inbox_dir/<email_id>/raw.eml and each saved file to inbox_dir/<email_id>/<n>_<name>, n counting
  every saved file of the email (zip members included), all written atomically. Filenames: basename after
  / and \, only letters, digits, space, . _ -, stripped of outer spaces and dots, at most 150 characters
  (extension kept), empty = "attachment".
- One email = one transaction. Any exception rolls back that email only, removes its inbox_dir/<email_id>
  folder, is recorded as (uid, message) and the run continues; the source file is not marked done. A folder
  already present for a new email id (SQLite reuses a rolled-back rowid) is removed first. A mark_done error
  is only a WARNING (the next run sees a duplicate and retries it).
- File dedupe: an attachment whose sha256 is already in attachments (earlier files of the same email
  included) is skipped and not written to disk. A duplicate zip is skipped whole, members included.
- Zips are detected by the PK\x03\x04 magic, never the extension, and stored as an attachment with
  is_pdf False. A zip is rejected (row kept, no members used, WARNING) if it cannot be opened, has more than
  ingest.max_zip_files entries, or its declared uncompressed sizes add up to more than ingest.max_zip_mb MiB
  (zipfile never returns more than the declared size; a member whose data does not match fails its CRC and is
  skipped). Directories are skipped; names with a '..' part or absolute names (/, \, drive letter) and
  unreadable members (encrypted, bad CRC) are skipped with a warning. Members passing the PDF check become
  attachments with from_zip True and mime application/pdf; other members are ignored; no nested zips.
- PDFs: an attachment is a PDF when b"%PDF-" is in its first 1024 bytes, whatever its name. Each PDF gets a
  packet whose path is the attachment's path. Opened with PyMuPDF: needing a password -> FAILED "encrypted PDF
  (password required)"; an open error -> FAILED "unreadable PDF: <type>: <message>"; 0 pages -> FAILED
  "PDF has no pages"; more than ingest.max_pdf_pages -> FAILED "PDF has N pages, over the limit of
  max_pdf_pages=M"; otherwise RECEIVED. page_count is 0 when unknown. PDFs with only an owner password open
  and are accepted. Non-PDF files (png, txt, docx...) get an attachment row and no packet.
- ingest exit codes: 0 when every email was ingested or skipped as a duplicate (FAILED packets and rejected
  zips are recorded data, not run failures); 1 when an email failed and was rolled back or the IMAP source
  failed (SourceError); 2 for ConfigError (missing IMAP_HOST / MAIL_USER / MAIL_APP_PASSWORD, inbox_dir
  outside data_dir).
- Manifest rule: training and evaluation need ground-truth boundaries, so both live in quorum.eval (the only
  package allowed to read manifest.jsonl): quorum.eval.split_data loads it through dataset_stats.load_manifest,
  and train_splitter / split_eval use split_data. Pipeline code (quorum.split, quorum.pipeline) never reads it,
  never imports quorum.eval, and never mentions the manifest; tests/test_manifest_isolation.py checks this.
- Split settings: paths.processed_dir (data/processed, must be inside data_dir, else ConfigError),
  paths.models_dir (models), paths.features_dir (data/features); split.method rules | pairwise | hybrid | llm
  (default pairwise), split.cv_folds (5, company folds for train-splitter validation; replaced
  validation_fraction, whose single random hold-out of 6 companies was mostly energy and utilities).
- Page features (quorum.pdfutils.pages): one page.get_text("dict") pass per page; lines rebuilt from spans in
  block order. top_lines = first 12 non-empty lines, bottom_lines = last 3; largest_font_text = non-blank spans
  within 0.5pt of the largest size (max 200 chars); char_count = non-whitespace characters; digit_ratio =
  digits / char_count. A blank page has empty text and zero/None features.
- Footer number (footer_page_number, footer_prefix): read from the lowest text row (lines whose tops are within
  2pt of the lowest), at any height, its lines tried right to left. Chromium prints an HTML page's footer right
  after its content, so the lowest row is the footer wherever it sits (a bottom-10% test missed most of them).
  Forms: "Page N" / "Page N of M" (1-9999); "Page F-12", "F-12", "F - 12", "A-3", "S-1" (1-2 letters, prefix
  upper-cased, 1-999); a bare "12" or "- 12 -" (1-999, so a bare year never counts); a short line (<= 40 chars,
  with letters) that ends or starts with an integer 1-999 ("2025 FORM 10-K 28", "50 MASTERCARD 2024 FORM
  10-K"), every other purely numeric token being a year (19xx/20xx), else it is a table row. Known limit: a
  page whose last line is a bare small number (a table value) reads it as a page number.
- footer_step(prev, cur): "continues" (both known, same prefix, cur == prev + 1), "breaks" (both known, same
  prefix, any other number), else None: a missing footer or a different section (page 98 then F-1) is never a
  break. Rule evidence, train companies only: 25 random train FULL packets (18 companies, 4,512 pages) gave
  2,070 footers (vs 196 under bottom-10% plus suffix-only) and, inside documents, 909 continuing pairs and 21
  breaks (vs 19 continuing).
- Splitter protocol (quorum.split.base): predict_starts(pages) returns 0-based starts, sorted, unique, always
  with 0 (empty for no pages), via normalise_starts; method is what actually ran and is stored as
  documents.split_method (a splitter that fell back reports "rules"). starts_to_ranges gives 0-based inclusive
  ranges. write_documents writes out_dir/<n>.pdf (n 1-based) with insert_pdf, garbage=3, deflate=True,
  no_new_id=True, through write_atomic.
- Rules (quorum.split.rules): a page starts a document when it has a start cue and no veto. Cues:
  exhibit_label_changed (see exhibit labels); cover page ("SECURITIES AND EXCHANGE COMMISSION" and FORM
  10-K/10-Q/8-K within the first 15 non-empty lines); press release ("FOR IMMEDIATE RELEASE" in the top lines,
  or one top line with "reports" and "quarter"/"results"); certification ("CERTIFICATION PURSUANT TO" /
  "CERTIFICATION OF" in the top lines); page_reset (footer_step is "breaks", cur == 1 and prev > 1: both
  numbers known, same section). Vetoes: "EXHIBIT INDEX" / "INDEX TO EXHIBITS" in the top lines, fewer than 30
  non-whitespace characters, "intentionally left blank", a top-3 line that is SIGNATURE(S). Neutral signals
  (pairwise features only): exhibit_header, exhibit_label_same. Page 0 is always a start. EDGAR wrapper lines
  are never a cue.
- Exhibit labels (rounds 4-5, quorum.split.rules): parse_exhibit_label reads the first 3 non-empty lines; a
  line counts only if it starts with "Exhibit <label>" (any length since round 5), the label followed by the
  end of the line, whitespace, ":", "-", an em dash or an en dash and then any title. So "as described in
  Exhibit 10.3" never counts, nor do "Exhibit Index", "Exhibit Number", "Exhibit No." (no label) or
  "Exhibit 10.3." (another character after the label). Labels: \d{1,3}([.-]\d{1,3}){0,3}, an optional letter,
  an optional "(xx)" sub-label, or the same in parentheses: "Exhibit 10.14.6", "EXHIBIT 21", "Exhibit (10-22)",
  "EXHIBIT (99-1)", "Exhibit 10(tt)", "Exhibit 10.3 Form of Shareholder Value Award ...", "Exhibit 21 - MERCK
  & CO., INC. SUBSIDIARIES". Normalised upper-case, "-" read as "." ("10-22" = "10.22"), outer parentheses
  dropped, "10(tt)" = "10(TT)". XBRL exhibits (101, 104 and any 101.x / 104.x) give no label (the next top
  line is tried), so "Exhibit 101:" on a 10-K's last pages never fires. A page whose top lines say "Exhibit
  Index" / "Index to Exhibits" gives no label: it lists labels, and without this rule (once the length limit
  went) its "Exhibit 21.1 Subsidiaries ..." row made the real EX-21.1 page right after it look like the same
  label. The current label is compared with the most recent label on the previous 3 pages (recent_labels), so
  one unlabelled page inside a running-header exhibit (X, none, X) does not make the next page look new:
  exhibit_header = a label is present; exhibit_label_same = it equals that recent label;
  exhibit_label_changed = present and different or no recent label. Only exhibit_label_changed is a start cue,
  so a running header ("Exhibit 19" on every page) never is. Two documents with the same label back to back
  (company A's then company B's "Exhibit 31.1" certification in a bundle) still split through their other
  cues (certification).
  Evidence (diagnose-split --oof). Round 3: running headers on every exhibit page in COP, INTC and NEE fired
  exhibit_header on every page (many rules false starts, pairwise p 0.5-0.9); P&G "Exhibit (10-22)",
  "EXHIBIT (21)", "Exhibit (4-13)", "EXHIBIT (99-1)" and NEE "Exhibit 10(tt)" were not recognised (31 missed
  starts in two P&G packets, p near 0); "Exhibit 31.2" right after 31.1 was missed (p 0.46 vs threshold 0.47).
  Round 4: long label lines (LLY, MRK titles after the label) were rejected by the 40-character limit, and XBRL
  "Exhibit 101:" pages at the end of 10-Ks fired as exhibit starts.
- Pairwise features (quorum.split.pairwise, for page i and page i-1): BASE_FEATURES = every rules signal of
  page i (0/1), tf-idf cosine with the previous page (rows are L2-normalised, so the dot product),
  footer_continues and footer_breaks (footer_step; both 0 when either footer is unknown or the sections differ,
  so unknown is no longer the same as a break), char ratio (cur+1)/(prev+1), digit_ratio difference, largest
  font size, uppercase share of the top lines, first top line changed (lowercased, digits stripped).
  CONTEXT_FEATURES = prev_rules_start and next_rules_start (the rules' start decision for pages i-1 and i+1;
  page 0 counts as a start, past the end as 0). A Variant picks BASE_FEATURES minus drop, plus the context
  features if context, and balanced (class-balanced sample_weight, n / (2 * class count)).
- Splitter model: models_dir/splitter.joblib is bundle version 5 (3: footer_continues / footer_breaks and the
  new footer rule; 4: exhibit labels; 5: label edge cases), a dict {version, variant, feature_names, vectorizer
  (None when tfidf_cosine is not used), model, threshold, veto_threshold, strong_threshold, validation (OOF
  metrics and recommended method), trained_at}, written atomically. load_bundle raises FileNotFoundError, or
  SplitterModelError for an unreadable file, any other version (older bundles fall back to rules with one
  warning through get_splitter), unknown feature names, or tfidf_cosine without a vectoriser. Page i starts a
  document for pairwise when predict_proba >= threshold. train-splitter also writes
  models_dir/splitter_oof.joblib {version, trained_at (the bundle's), variant, threshold, veto_threshold,
  strong_threshold, probs {packet_id: OOF probabilities of pages 1..n-1}} for diagnose-split --oof.
- get_splitter(settings): rules -> RulesSplitter; pairwise / hybrid -> PairwiseSplitter / HybridSplitter
  from the bundle, or RulesSplitter with one WARNING when the model is missing or unusable (old bundles
  included); llm -> LlmSplitter. The CLI builds one splitter per run.
- LLM: quorum.llm.provider.get_provider returns None for LLM_PROVIDER=none, and for any other name (none is
  implemented yet) with a WARNING. LlmSplitter without a provider logs one WARNING when built and returns the
  rules output (method "rules"). With a provider: windows of 6 pages stepping by 5 (overlap 1; the overlap page
  is context, its decision belongs to the previous window), first 25 lines per page labelled Page 1..6, reply
  {"starts": [window-local page numbers]}; a window that raises or answers in another shape uses the rules
  starts for its own pages with a WARNING.
- Feature cache: features_dir/<packet_id>_<sha256 of the PDF bytes on disk>_v<FEATURES_VERSION>.joblib =
  {version, pages}, FEATURES_VERSION 5 (3: the footer rule; 4 and 5: bumped with the exhibit-label rounds, which
  change no PageFeatures field, as clean resets). The sha256 is computed from the file, never taken from the
  manifest, so a rebuilt or re-rendered packet always misses; another version inside the file or an unreadable
  file is recomputed and rewritten atomically. Only quorum.eval uses it; split_packet always extracts features.
- train-splitter validation: grouped 5-fold (split.cv_folds) by company, stratified by sector from
  splits.jsonl: per sector (sorted; missing = Unknown) the sorted tickers are shuffled with Random(dataset.seed)
  and dealt round-robin with one counter across sectors (k = min(cv_folds, companies); at least 2 companies).
  In fold k a packet is fitted only if none of its companies is in fold k; its out-of-fold (OOF) probabilities
  come only from the fold that holds all of its companies. Bundles whose companies span folds are never scored
  (counted in the log and in split_ablation.json), so no packet is scored by a model that saw one of its
  companies. Every choice below is made on OOF scores, never on test; the chosen variant is then refit on all
  train packets (TfidfVectorizer sublinear_tf, max_features 20000, english stop words, if the variant uses
  tfidf; GradientBoostingClassifier(random_state=seed)) and saved.
- train-splitter ablation: variants baseline, (a) a_no_company (drop tfidf_cosine, first_line_changed),
  (b) b_context (add prev/next rules_start), (c) c_balanced (sample_weight), (d) d_no_style (drop
  top_upper_share, largest_font_size: on real data top_upper_share made all-caps body headings look like
  starts). Then a greedy combination: from baseline, add the changes that beat it, largest gain first, keeping
  each only if OOF F1 improves. Each variant tunes its own threshold over 0.05..0.95 (best micro boundary F1,
  ties closest to 0.5); the variant with the best OOF F1 is kept (ties: the earlier, simpler one). The table goes
  to project_root/reports/split_ablation.json.
- Hybrid (quorum.split.hybrid): page i starts a document when (the rules call it a start and p_i >=
  veto_threshold) or p_i >= strong_threshold, p_i being the chosen variant's probability; page 0 always starts.
  Tuned on the OOF probabilities over veto 0.00..0.50 x strong 0.80..0.99 (step 0.01) for micro boundary F1;
  ties go to the setting closest to the rules alone (higher strong, then lower veto).
- Method choice: train-splitter reports rules, pairwise and hybrid on the same OOF packets (overall and per
  kind: precision, recall, F1, exact match) and recommends the best OOF F1 (ties: rules, then pairwise, then
  hybrid). It never edits settings.yaml; split.method is changed by hand.
- Split metrics (quorum.eval.metrics): boundaries are starts except page 0, counted micro over packets.
  Precision is 1 when nothing is predicted, recall 1 when there is nothing to find, F1 0 when P + R = 0.
  Exact match = true documents whose (start, end) is predicted / true documents.
- eval-split: test packets only; methods rules, pairwise and hybrid if the model loads, llm if get_provider
  returns one. Per method: overall and per-kind precision / recall / F1, exact match, seconds per packet
  (predict_starts only, features cached), and up to 5 worst packets (false + missed starts, then packet_id).
  Writes project_root/reports/split_eval.json. A packet that cannot be read is listed as an error and skipped.
  It is for reporting only; no threshold or method is chosen from it.
- split_packet(session, packet_id, settings, splitter=None): only RECEIVED or SPLIT packets (others are
  "skipped", unknown ids "missing", no event). Writes a STARTED event, then reads features, predicts and writes
  the documents into a staging folder processed_dir/.<id>-*. Any error there removes the staging folder, sets
  the packet FAILED with error "split: <Type>: <message>" and current_stage "split", writes a FAILED event with
  duration_ms and returns without raising; earlier documents and files stay. On success the packet's documents
  are deleted (the database cascade does the rest), the staging folder replaces processed_dir/<id>/, Document
  rows get 1-based doc_index / start_page / end_page and the data_dir-relative path, the packet becomes SPLIT
  (error cleared) and an OK event records "<n> documents (<method>)" and duration_ms. It flushes and never
  commits. ConfigError (processed_dir outside data_dir) and database errors propagate.
- split CLI: split --packet ID ... | --all (every RECEIVED packet), one transaction per packet. Exit codes:
  0 every packet split (or none to split), 1 any packet failed, skipped or missing, 2 ConfigError.
  train-splitter: 0, or 2 for DatasetError (no manifest or splits.jsonl, no train packets, fewer than 2
  companies, one class, nothing scored out of fold). eval-split: 0, 1 if any test packet could not be read, 2
  for a missing manifest.
- diagnose-split (--packet ID ... | --oof) [--top N] [--method M] [--edgar-scan] (quorum.eval.split_diagnose).
  --oof (the default way to look at errors): the train packets in splitter_oof.joblib, each scored by a model
  that never saw its companies; rules from cached features, pairwise as p >= threshold, hybrid from the saved
  veto/strong thresholds; the N packets (default 5) with the most boundary errors per method (rules, pairwise,
  hybrid; --method llm is refused). The sidecar must match the model's trained_at and every packet must still
  be a train packet of the same length, else DatasetError (retrain). --packet: manifest packets of any split
  with the saved model; the report says "TEST SET - use sparingly" when a test packet is included and marks
  train packets as in-sample. Per packet and method: true vs predicted starts and, for each false start and
  missed start, the page (1-based, 0-based in brackets), the pairwise probability (n/a without a model), the
  rules signals that fired, the footer (with its section prefix) and the first 3 top lines. Logged through
  quorum.cli and written to project_root/reports/split_error_analysis.md. Exit codes: 0, 1 for an unknown
  packet id, 2 for DatasetError (no manifest, stale packets, no usable model or sidecar).
- EDGAR wrapper label leak (found in round 2, fixed in round 3): rendered exhibits started with the EDGAR SGML
  wrapper printed as a line such as "EX-21 4 nke-20250531exhibit21.htm EX-21" (type, sequence, filename),
  which a real mailroom PDF would not carry. The round-2 diagnose-split --edgar-scan found it on the first
  page of 1013 of 1343 rendered documents: 85-100% of exhibits by type, 0% of 10-K/10-Q/8-K main documents, so
  it marked document starts. Fixed at the source by strip_edgar_wrapper (RENDER_VERSION 2); every dataset file
  must be re-rendered and the packets rebuilt, and a scan of the re-rendered output should find 0. The scan
  (pattern ^(EX-\d+(\.\d+)?[A-Z]?|10-K|10-Q|8-K)(/A)?\s+\d+\s+\S+\.(htm|html|txt)\b per line, over
  rendered.jsonl status ok, never the manifest) stays as a check: documents, documents whose first page has
  it, pages, pages with it, by doc_type and ticker, in reports/edgar_header_artifact.json and
  split_error_analysis.md. Re-rendered (round 3): 0 of 1345 documents and 0 of 31,197 pages.
- Splitter results on real data (OOF = train-splitter validation; test = eval-split). Round 2, before the
  EDGAR and footer fixes, so they include the leak: OOF F1 rules 0.853, pairwise 0.907, hybrid 0.912; test F1
  rules 0.886, pairwise 0.707, hybrid 0.843 (test errors almost all MA and NKE body pages: running headers and
  footers the old parser could not read, so a missing footer looked like a page-number break). Round-2
  ablation per variant: not recorded (superseded by round 3). Round 3 (re-rendered, rebuilt; 224 packets,
  34,389 packet pages): OOF F1 rules 0.840, pairwise 0.899, hybrid 0.900; variant b_context chosen, every
  variant within 0.02 of the others. Round-3 test numbers are not recorded here. Round 4 (exhibit labels): OOF
  F1 rules 0.911, pairwise 0.965 (P 0.985, R 0.946), hybrid 0.960; variant c_balanced chosen; singles exact
  match 1.000.
  Round 5 (final; 5 company folds, 142 packets scored out of fold, 23 cross-fold bundles left out): OOF F1 per
  variant baseline 0.968, a_no_company 0.966, b_context 0.965, c_balanced 0.970, d_no_style 0.949; c_balanced
  chosen (19 features); pairwise threshold 0.85, hybrid veto 0.50 / strong 0.99. OOF P / R / F1 / exact: rules
  0.869 / 0.959 / 0.912 / 0.875; pairwise 0.980 / 0.961 / 0.970 / 0.940; hybrid 0.976 / 0.962 / 0.969 / 0.938.
  Recommended (best OOF F1) and configured split.method: pairwise. Test, eval-split on the 59 test packets, run
  once after the freeze, P / R / F1 / exact: rules 0.833 / 0.919 / 0.874 / 0.780; pairwise 0.935 / 0.901 /
  0.918 / 0.852; hybrid 0.941 / 0.886 / 0.913 / 0.831 (pairwise by kind: full F1 0.925, exact 0.870; bundle F1
  0.821, exact 0.667; single exact 1.000). The splitter is not changed based on these test numbers.
- Splitter frozen after round 5: no further splitter changes from OOF diagnosis (features, rules, variants,
  thresholds or method). The round-5 retrain is final; the test set was then evaluated once with eval-split
  (after the freeze) and that result is reported as it is, with no change made in response to it.
- Singles have no boundaries, so their boundary precision / recall / F1 is degenerate (1.0 when nothing is
  predicted, 0.0 for any false start); exact match is the number reported for them.
- Known limitations of the frozen splitter: exhibits with no text label on their first page (MRK award terms,
  NVDA grant notices, COP's logo-only exhibit first pages), where only the other cues or the pairwise model can
  find the start; INTC's non-standard 10-K layout; and in exhibit-index pages, a wrapped line that starts
  with "Exhibit 4.6 to PepsiCo, Inc.'s Current Report ..." is read as an exhibit header (round-5 OOF: 3 false
  starts in pkt_0129). Recorded, not fixed, because the splitter is frozen.
- Test-set disclosure: test packets were diagnosed once in round 2 (diagnose-split on pkt_0092, 0093, 0112,
  0113, 0114); in round 3 MA/NKE test pages were counted once to compare footer rules, and an earlier
  25-packet comparison sampled FULL packets from both splits. The footer rule was then justified again on
  train companies only. From round 3 on, errors are studied with diagnose-split --oof only; test packets are
  used for the final eval-split numbers and nothing else.
- Phase 6 -> 7 input contract: a document's extractions rows use field names company_name, form_type,
  period_end (text in raw_text, stripped; period_end strict ISO YYYY-MM-DD, anything else counts as missing;
  value NULL) and revenue, net_income, eps_diluted, total_assets, cash_and_equivalents, operating_cash_flow
  (the normalised number in value; multiplier is informational and never applied again). When several rows
  exist for a field, the newest (created_at, then id) wins, so a HUMAN correction overrides.
- Reconcile settings (settings.reconcile): match_threshold 92, review_threshold 80 (token_sort_ratio, 0-100),
  report_date_tolerance_days 3, money_rel_tol 0.005, eps_abs_tol 0.01, verified_min_matches 5,
  doc_conf_review 0.6, annual_min_days 330, annual_max_days 380. Paths: settings.paths.sector_map
  (config/sector_map.csv) and settings.paths.analysts_csv (config/analysts.csv).
- Entity match (quorum.reconcile.entity): normalise_name casefolds, turns punctuation into spaces, drops inc
  incorporated corp corporation co company ltd plc holdings group the, and collapses spaces. match_entity runs
  rapidfuzz extractOne with fuzz.token_sort_ratio over every companies row (the whole registry), ordered
  in_universe desc then cik so a tie picks a universe company. >= match_threshold MATCHED, >= review_threshold
  NEEDS_REVIEW, else UNMATCHED with cik None; an empty name or registry is (None, 0.0, UNMATCHED). The
  normalised names are cached per process, keyed by (engine URL, company count, max(updated_at)), so a
  sec-sync or another database rebuilds it. reconciliations.match_score stores score / 100 (0-1, 3 decimals),
  the scale the demo seed uses.
- SEC name tags: before the other steps, normalise_name replaces tags between slashes (/[a-z]{2,6}/, case-insensitive: /DE/, /NY/, /MD/, /PA/, /NEW/) with a space, so registry names such as "OCCIDENTAL PETROLEUM CORP /DE/" match at 100.
- find_filing: sec_filings row of the matched cik with exactly the document's form (doc_type, never the
  extracted form_type) and a report_date within report_date_tolerance_days of period_end; nearest first, then
  newest filing_date, then accession.
- sec_value: concepts in config/field_concepts.yaml priority order, the first with a qualifying fact wins. A fact
  qualifies with the field's unit and accn == the matched accession, start NULL for instant fields, start set
  for duration fields and, for a 10-K, (end - start) within annual_min_days..annual_max_days. The stage passes
  the matched filing's report_date as period_end; end == report_date is preferred, else the closest end within
  report_date_tolerance_days (then earlier end, then id). A prior-year fact in the same filing is ~1 year away,
  so it can never fall inside that window.
- compare: no SEC value NOT_IN_SEC (checked first), no extracted value NOT_EXTRACTED. rel_diff is signed
  (extracted - sec) / |sec| and NULL when sec is 0. Money fields MATCH when |rel_diff| <= money_rel_tol (sec 0
  matches only 0); EPS when |extracted - sec| <= eps_abs_tol. Both bounds are inclusive and a difference equal
  to the tolerance up to float noise (math.isclose, rel 1e-9) counts as within it, e.g. 1.01 vs 1.00 for EPS.
- filing_status for a 10-K, first rule wins: entity UNMATCHED or no filing UNMATCHED_ENTITY; entity
  NEEDS_REVIEW or doc_type_conf < doc_conf_review (NULL counts as low) NEEDS_REVIEW; any MISMATCH MISMATCH;
  >= verified_min_matches MATCH VERIFIED; else PARTIAL.
- reconcile_document (quorum.reconcile.stage): always deletes the document's reconciliation first (field_checks
  go by cascade), then dispatches on doc_type stripped and upper-cased. 10-K: entity + filing + the six field
  checks (only when a filing was found; without one no field checks are written). 10-Q and 8-K: entity +
  filing lookup, filing_status NOT_APPLICABLE, no field checks. EX-* and anything else (NULL, 10-K/A, unknown)
  return None and leave no row. reason is a "; "-joined explanation (None for a clean VERIFIED). Flush only.
- Routing (quorum.route.assign.route_document): only documents with a reconciliation (else None). Sector is
  General for an UNMATCHED entity, else companies.sector when set, else sector_for_sic(companies.sic) (first
  matching sector_map.csv range, else General). Analyst: role analyst of that sector (General analysts if the
  sector has none, RoutingError if neither) with the fewest open assignments (decision IS NULL, by analyst_id),
  ties by id. Queue REVIEW when filing_status is MISMATCH, PARTIAL, NEEDS_REVIEW or UNMATCHED_ENTITY, or
  documents.needs_review, or entity_status is not MATCHED (so an unmatched 10-Q/8-K is reviewed too); the
  reviewer is the role reviewer with the fewest open assignments by reviewer_id, ties by id. Otherwise
  AUTO_CLEARED with no reviewer. analysts.csv capacity is read but not enforced.
- Re-routing deletes the document's undecided assignments before counting load, then adds a new one even when
  a decided assignment exists; decided assignments are never touched. Flush only.
- Phase order: Phase 5 Part B (statement-page finder, classify/page_classifier.py) is built together with Phase 6
  (extraction) while Phase 5 Part A (document classifier) waits for Phase 4 (splitter). Figures for 10-Ks only;
  cover fields for 10-K, 10-Q and 8-K.
- Statement-page labels: data/labels/statement_pages.csv (ticker, accession, statement, pages) holds hand labels
  for all 20 test-split 10-Ks (10 test companies x 2; not 40, since only 20 exist). pages are 1-based within the
  10-K main document ("45", "45;46" or "45-47"; "none", "n/a" or "-" = the statement is not in the document;
  empty = not labelled yet, listed as unlabelled_rows and not scored, never an error); statement is income /
  balance / cash_flow (or the enum value). Extra columns (the template's pdf_path) are ignored. Patterns and
  synonyms are tuned on train 10-Ks only, from reports/extract_eval_train.json; never on the labelled test set.
- Hand labels skipped for time (Phase 6 tuning round, 2026-12-15): the 20 test 10-Ks were not hand-labelled, so
  eval-statement-pages has no labels to score and was not run. Page-finder quality is reported instead through
  extract_eval's miss causes: every MISMATCH / NOT_EXTRACTED is attributed to page_finder or row_matching, with
  the rows where the SEC value is printed. The labelling tools (list-10ks, label-template, eval-statement-pages)
  stay for when labels are made.
- find_statement_pages(pdf, first_page, last_page): pages are 1-based in the PDF given. A title counts only in the
  top 10 non-empty lines, on a line of <= 80 characters (whitespace collapsed) that does not end with a period;
  two consecutive top lines are also tried joined when the result fits (a title wrapped as "... consolidated
  statements of" / "cash flows"). Titles: income CONSOLIDATED STATEMENTS? OF (OPERATIONS|INCOME|EARNINGS) or
  CONSOLIDATED INCOME STATEMENTS?, never on a line containing COMPREHENSIVE; balance CONSOLIDATED BALANCE SHEETS? or
  STATEMENTS? OF FINANCIAL (POSITION|CONDITION); cash flow CONSOLIDATED STATEMENTS? OF CASH FLOWS?. Title shape: only
  a parenthetical or "continued" may follow the title, and the words before it (a company name, if any) may not end
  in the/our/of/on/in/to/from/for/and/analysis, so MD&A and note headings ("Impact of derivatives on the
  Consolidated balance sheets", "ANALYSIS OF THE CONSOLIDATED STATEMENTS OF CASH FLOWS", "CONSOLIDATED BALANCE
  SHEETS AND CASH FLOWS ANALYSIS") are not titles. A main page needs its title and digit share (digits /
  non-space chars) > 0.12; score = 0.5 + 0.2 + 0.3 for the anchor (net income/earnings, total assets, operating
  activities) - 0.6 for a notes/index heading (a title-like top line starting "Notes to" / "Index to"; a sentence
  mentioning "the notes to consolidated financial statements" is not one) or a table of contents (a contents
  heading plus >= 5 Item/Part or dot-leader lines; the "Table of Contents" link on every SEC page alone is not
  one). Minimum 0.6. Best score wins, ties go to the earlier page (so in a combined parent/subsidiary filing the
  parent wins).
- Digit-share threshold 0.12 (was 0.25, set on synthetic pages): measured on the train 10-Ks only, 136 of 166
  real statement pages scored <= 0.25 (median 0.21, 5th percentile 0.15) because SEC renders put every "$" and
  label on its own line, while prose pages carrying a title (auditor's report, MD&A and notes text) stay below
  0.10. Simulated on the train pages, 0.12 to 0.15 find a true page for 154 of 156 statements that have one.
- Title-only pages: a page with a statement title, <= 8 lines and digit share < 0.05 (the renderer pushed the table
  to the next page, as in DUK's parent statements) hands its titles to the next page when that page has no title
  of its own.
- Continuation: up to 2 following pages are kept while each has no other statement title in its title lines (a
  "(continued)" title of the same statement is fine), digit share > 0.12, the statement's anchor or >= 5 numeric
  lines in its first 15 lines, and is not another statement's main page. One statement_pages row per page.
- EX-13: when no statement is found and the 10-K mentions Exhibit 13 with "incorporated by reference" or "annual
  report to shareholders", a WARNING is logged and no pages are returned; EX-13 statements are not handled in v1.
- Tables (extract/tables.py): page.find_tables() first; a table is usable with >= 3 rows that have a label and a
  number, and is rejected when a cell holds two numbers, a cell holds numbers from several printed lines, or a
  row's words span more than one printed line (a label paired with the numbers of another line). Words are given
  to the cell holding their centre (a clip would cut a number overhanging the table edge). Lines above and below
  the chosen table come from the page's words and share its columns (EPS rows below a found table, GILD).
  Otherwise words within 3pt of each other vertically form lines; trailing cell-like tokens ("$", "(" and ")"
  merged in; a number-shaped fragment cut at the page edge such as "35,6" is still a cell, with no value) are the
  cells, clustered into columns by right edge (12pt); a column needs >= 2 cells and >= 20% of the fullest
  column's cells, so numbers inside text lines do not make columns. A line whose numbers are all years, or that
  holds >= 2 years ("... fiscal years ended June 30 2026 2025 2024"), is a header and gets no cells. Header years
  (19xx/20xx) are read above the first data row, a labelled line with numbers in >= 2 columns (1 for a
  one-column table), so a page-number line does not end the header; each goes to the nearest column centre
  (<= 60pt), the header line closest to the data wins.
- Row labels: config/field_concepts.yaml row_labels.<field>.labels, a priority-ordered list of lower-case labels;
  an entry ending in "*" is a prefix ("net income attributable to *"). fields.<field>.synonyms (read by the demo
  seed) and the XBRL concept lists stay untouched. Exact/prefix entries first, then rapidfuzz.fuzz.ratio >= 90
  against plain entries; ties by entry order, then reading order. A label is also tried without trailing
  parentheticals ("Cash and cash equivalents (Notes 1 and 2)"). row_labels.<field>.exclude lists labels a field
  never takes (net_income: "... attributable to common *", after preferred dividends). Rows containing
  noncontrolling / non-controlling are skipped. EPS: a bare "Diluted" row counts only after a line containing
  "per share", and its value must have two decimals (this skips the diluted share count); after the listed
  labels, any row saying "diluted"/"dilution" ("- Diluted", "Assuming dilution", "Basic and diluted", MRK's
  "... Assuming Dilution ...") is taken, rows about continuing operations after the others and discontinued
  operations never, then the first row under a "... diluted" per-share heading. Total assets: last, an unlabelled
  total row printed just before the "Liabilities ..." heading, also when that heading opens the next page (page
  numbers in between are ignored), at 0.75. Revenue lists no bank components, so a bank without one total
  revenue line gives NOT_EXTRACTED; a single bank total ("Total revenue, net of interest expense") is listed.
  Labels added in the tuning round came from train 10-Ks only.
- Column choice: the column headed with period_end's year; if years are printed but none is that year (or there
  is no period_end), the newest year's column at 0.75; only with no header years at all, the first numeric column
  at 0.75. A continuation page without its own header inherits the previous statement page's years. When two
  columns carry the chosen year, the one with more cells wins (JNJ).
- Units: "in thousands/millions/billions", "<unit> of (U.S.) dollars", a parenthetical opening with the unit
  ("(Millions, except per share amounts)"), or a line of <= 60 characters starting with it ("millions except
  per-share amounts") on the page, else the previous page. If
  neither has one, the multiplier stays 1, the field's confidence is capped at 0.75 and a WARNING with packet
  context is logged. Per-share values are never multiplied (and are not capped). value = printed number x
  multiplier (full units, as XBRL); raw_text is the printed cell with $ and spaces removed, e.g. "(1,234)".
- normalize.parse_number: parentheses or a leading minus mean negative; $, commas, spaces and footnote markers
  ((a) single letters, *, daggers) are ignored; a digit in parentheses is a negative number, not a footnote; lone
  dashes, n/a, NM and anything unparseable give None.
- bbox: page.search_for(raw_text), then the bare digits, keeping the hit whose centre lies on the label's line and
  whose right edge is nearest the chosen column; else the cell's own rectangle. [x0, y0, x1, y1] in PDF points,
  2 decimals, the format pdf_view.draw_box draws.
- Confidence: 0.95 exact/prefix label in the period-year column; 0.75 fuzzy label, fallback column or (money
  fields) no units, or the unlabelled total-assets row; 0.70 an LLM answer that passed the verbatim check; None
  when not found. Cover fields found by their regex get 0.95; a company_name from the fallbacks gets 0.75.
- Cover (first 2 pages of the range): form_type is the first FORM\s+(10-K|10-Q|8-K)\b, stored as "10-K", "10-Q"
  or "8-K" (10-KT / 10-QT do not match; "/A" amendments do); period_end by the document's classified form: 10-K
  "for the (fiscal) year ended <Month D, YYYY>", 10-Q "for the (fiscal) quarterly period / quarter ended <date>",
  8-K none (its cover has a report date, not a period); stored as ISO in raw_text, the date allowed up to 60
  characters after the phrase (two-column covers interleave "Commission file" between them, JPM).
  company_name (0.95) next to "Exact name of registrant(s)": the nearest plausible line within 4 above (classic
  cover), the next plausible line below when the marker ends with ":" (BAC), else the first plausible line within
  10 below (NEE's table cover). Without a usable marker (0.75): the first plausible line within 3 after
  "Commission file" (PG, ABT), else the first plausible line ending in a corporate suffix. Plausible: >= 2 letters,
  <= 80 characters, not starting with "(" or "a/an" ("An Illinois Corporation"), and no cover vocabulary (number,
  file, commission, address, ...) unless it ends in a corporate suffix ("Intercontinental Exchange, Inc.").
- LLM (extract/llm.py): only when LLM_PROVIDER is not none and only for the six numeric fields still missing, on
  their statement's pages, first verified answer wins. The reply needs row_label_quote, raw_value and
  column_header strings; it is kept only if the label and value appear word for word (whitespace collapsed) in
  the page text and the value parses. A local JsonLlm protocol mirrors Phase 4's LlmProvider (complete_json);
  provider_for returns None for every value until Phase 8 switches to quorum.llm.provider.get_provider.
- extract_document (extract/stage.py): reads packet.path over the document's start_page..end_page, deletes the
  document's statement_pages and its rules/llm extractions, then writes statement pages and one extraction row
  per field (9). Fields with a method=human row get no new row, so the correction stays the newest. Fields not
  found are stored with value/raw_text/page_no/confidence NULL (method rules). page_no is stored 1-based within
  the document (packet page - start_page + 1), matching documents.path and the Verification page. 10-Q and 8-K
  documents get the same treatment for the three cover fields only (extract_cover_fields, the first 2 pages of
  the range): old rules/llm rows and statement pages deleted, human rows win, one row per cover field, no
  statement pages and no figure rows; the result has cover_only set. Every other document (exhibits, OTHER,
  NULL) returns None after its old rows are removed. Flush only; Phase 8 wires it into the orchestrator.
- 10-Q / 8-K cover fields (fix, 2026-12-15): the entity-only reconciliation of 10-Q / 8-K reads company_name from
  extractions, but extraction ran on 10-Ks only, so every 10-Q and 8-K was UNMATCHED ("no company_name
  extracted", NOT_APPLICABLE) and went to review; in the 2026-12-15 end-to-end run all 4 NOT_APPLICABLE
  reconciliations were such 10-Qs (MCD x2, NKE, BMY). Checked on train-split main documents only (rendered.jsonl,
  no test document, no eval run): the 61 train 10-Ks keep the same form_type; covers give a company_name for
  60/62 10-Qs (the 2 misses are ADBE's unreadable PDF copies) and 30/30 8-Ks, period_end for 60/62 10-Qs.
- Evals: the 10-Ks are the true documents cut from the FULL packets by the manifest, each accession once (its
  first FULL packet by packet_id). eval-statement-pages is test-only and writes reports/statement_pages_eval.json
  (first-page and exact page-set accuracy per statement). Before scoring, the manifest range length must equal
  the page count of the rendered 10-K PDF (rendered.jsonl main row, pdf_dir/<pdf_path>); a mismatch, a missing
  rendered row/file or a label for a non-test accession is an error for that document (exit 1).
- eval-extract --split train|test (default train): train covers every train-split 10-K with XBRL as ground truth
  and writes reports/extract_eval_train.json, the only report used for tuning; test writes reports/extract_eval.json
  and is meant to be run once. SEC values and match decisions reuse facts_check.sec_value / compare. Each
  MISMATCH or NOT_EXTRACTED is labelled page_finder (statement not found, found pages miss the labelled ones, or
  the SEC value is not printed on the found pages) or row_matching, with up to 5 places where the SEC value is
  printed (document page, row label, printed text), statement pages first.
- Report paths: reports/ is settings.project_root / "reports" (as Phase 4's split eval does); labels are
  settings.paths.data_dir / "labels" / "statement_pages.csv"; no config.py change.
- export-excel writes reports/extractions.xlsx (or --out): one row per 10-K document with email subject, packet id,
  attachment, document id, company (matched registry name when reconciled, else the extracted name), form, period,
  the six newest values and the Phase 7 filing_status.
- CLI: extract-doc, eval-statement-pages, eval-extract and export-excel live in quorum/cli_extract.py (logger
  "quorum.cli") and are registered by cli.build_parser, so cli.py merges cleanly with Phase 4. extract-doc --pdf
  PATH --pages A-B needs no database; eval-extract and export-excel exit 2 when the database file is missing.
- Labelling helpers (read-only on the dataset, built on eval/tenk_docs.list_tenks; each accession once, from its
  first FULL packet): list-10ks --split train|test logs one line per 10-K with ticker, accession, report date,
  the absolute path of the rendered 10-K PDF (rendered.jsonl main row, pdf_dir/<pdf_path>; with several main rows
  for one accession, as ADBE's HTML 10-K plus a PDF copy, the one whose page count equals the manifest range,
  else the lowest sequence; the same choice feeds eval-statement-pages' page-basis check), its page count
  ("missing" if absent) and packet id + page range. label-template writes
  data/labels/statement_pages_template.csv (ticker, accession, statement, pages, pdf_path; INCOME, BALANCE,
  CASH_FLOW rows per test-split 10-K, pages empty), atomically; it never writes statement_pages.csv and exits 1
  if the template exists unless --force. The template is copied to statement_pages.csv once filled in.
- Phase 6 tuning round (2026-12-15, train-split 10-Ks only; no test 10-K, test eval or label file was read):
  eval-extract --split train on all 59 train 10-Ks, before -> after. revenue 18/58 -> 50/58, net_income 23/58 ->
  58/58, eps_diluted 21/56 -> 56/56, total_assets 3/58 -> 58/58, cash_and_equivalents 4/58 -> 54/58,
  operating_cash_flow 0/58 -> 58/58; company_name 48/59 -> 59/59, form_type 59/59, period_end 57/59 -> 59/59.
  Misses by cause before: 260 page_finder, 17 row_matching; after: 10 page_finder, 2 row_matching. The general
  causes fixed: digit-share threshold, title shape, wrapped titles, "Consolidated Income Statement", title-only
  pages, notes-penalty headings, unit phrasings, header years beside units text, page-number and stray-text
  columns, clipped cells, rows below a found table, misaligned table rows, EPS wordings, net income to common
  stockholders, note-reference parentheticals, unlabelled total assets, two-column covers and covers without
  "Exact name of registrant", and the rendered-PDF choice for filings with two main documents (ADBE).
- Remaining train misses after tuning (not fixed; none is a general extraction cause):
  XBRL concept differs from the printed total: AXP revenue (Revenues = non-interest revenues, printed total is
  net of interest expense), BLK, DUK and NEE revenue (the first matching concept is a narrower revenue figure);
  CVX cash and JPM cash (the XBRL value is a cash figure printed only on the cash flow statement or not at all).
  Label conflict: CVX's XBRL revenue is "Total Revenues and Other Income" while PSX's is "Sales and other
  operating revenues" on the same layout; label order keeps the component first (PSX right, CVX wrong).
  These belong to Phase 7's concept order or per-company review, not to row matching.
- Document classes (quorum.classify.doc_classifier, Phase 5A): 10-K, 10-Q, 8-K, EX-10, EX-21, EX-23, EX-31, EX-32,
  EX-99, OTHER. normalise_type strips and upper-cases the SEC TYPE; 10-K / 10-Q / 8-K exactly; EX-<n> with any
  suffix (EX-31.1, EX-10.14.6, EX-99.1A) -> EX-<n> when that is a class; everything else (10-K/A, 10-Q/A, EX-4,
  EX-19, EX-97, EX-101.INS, empty) -> OTHER.
- Classifier input: the page text of the document's first 2 pages and its last page (classifier_pages,
  document_text, joined by a blank line), page text built by pdfutils.pages.page_features_from_dict, never a
  filename or manifest field. Training slices the cached packet page text by true range; inference
  (read_document_text) opens the document PDF and reads only those pages; both go through document_text.
- Classifier model: FeatureUnion(word TF-IDF 1-2 grams, max_features 20,000; char_wb TF-IDF 3-5 grams,
  max_features 50,000 (the cap keeps CV fast and the model file small); both sublinear_tf) ->
  LogisticRegression(class_weight="balanced", max_iter 2000). Confidence = top class probability.
  documents.needs_review = confidence < classify.review_confidence (0.6; exactly 0.6 is not reviewed).
  classify.cv_folds 5. reconcile.doc_conf_review is a separate knob, also 0.6.
- Classifier bundle: models_dir/doc_classifier.joblib {version 1, classes, c, pipeline, trained_at, validation},
  written atomically. load_bundle raises FileNotFoundError, or ClassifierModelError for an unreadable file,
  another version or other classes.
- train-classifier (quorum.eval.train_classifier): true documents of TRAIN packets (EvalPacket.docs carries
  ticker, raw_type, accession per true range), page text from split_data.cached_features (keyed by the packet
  PDF's sha256), deduplicated by (accession, raw_type), first packet_id wins (a 10-Q main or EX-99.1 can be in a
  FULL and a BUNDLE packet). C from (0.1, 0.3, 1, 3, 10, 30) by best OOF macro-F1 (ties: smaller C) over the
  splitter's company folds (train_splitter.company_folds, sector-stratified, k = min(cv_folds, companies)); in
  each fold the vectorisers are fitted on that fold's training documents only. Every document has one company,
  so every document is scored out of fold. The chosen C is refit on all train documents. Writes
  project_root/reports/classify_cv.json: per-C accuracy / macro-F1, chosen C, class counts, and OOF accuracy,
  macro-F1 (over classes present in truth or prediction), per-class P/R/F1/support, the 10x10 confusion matrix
  (rows true, columns predicted), the top 5 confusions and the share below 0.6 with accuracy on each side.
- eval-classify (quorum.eval.classify_eval): test-split true documents (same dedupe), true boundaries, so it
  measures the classifier alone; same metrics plus the model's trained_at and C in
  project_root/reports/classify_eval.json. An unreadable test packet is listed in errors and skipped. Reporting
  only: run once, by hand, after training; nothing is tuned from it.
- classify_document(session, document_id, settings, classifier=None) (quorum.classify.stage): ok writes doc_type,
  doc_type_conf (3 decimals) and needs_review (overwritten, so a re-run can clear it); an unreadable PDF (failed)
  sets doc_type and doc_type_conf NULL and needs_review; no text on the chosen pages (no_text) sets doc_type
  NULL, doc_type_conf 0.0 and needs_review; an unknown id (missing) writes nothing. A missing or unusable model
  raises. Flush only; no packet status or pipeline_events (the packet-level classify step belongs to the
  orchestrator). quorum.classify never reads the manifest or imports quorum.eval (test_manifest_isolation).
- Classifier exit codes: train-classifier 0, or 2 for DatasetError (no manifest or splits.jsonl, no train
  documents, fewer than 2 classes or companies, a fold whose training documents have one class). eval-classify
  0, 1 if a test packet could not be read, 2 for a missing manifest or a missing / unusable model.
- Classifier results (train-classifier, OOF over 5 company folds, 990 train documents, 60 duplicates dropped):
  C=1 chosen (C 1-30 tie at macro-F1 0.981, smaller wins; C 0.1 0.980, 0.3 0.974). OOF accuracy 0.992, macro-F1
  0.981; weakest class EX-99 (recall 0.808, F1 0.894). Top confusions: EX-99 -> EX-21 (3), 10-K -> 10-Q (2),
  EX-99 -> OTHER (2), OTHER -> EX-10 (1). 82 documents (8.3%) fall below 0.6 (accuracy 0.915 there vs 0.999
  above). Test (eval-classify) not run yet.
- Orchestration (quorum.pipeline.orchestrator): process_packet(session, packet_id, settings, models=None,
  from_stage=None) runs split -> classify -> extract -> reconcile -> route, starting from the packet's status:
  RECEIVED split, SPLIT classify, CLASSIFIED extract, EXTRACTED reconcile, RECONCILED route; ROUTED and FAILED are
  final. Each stage sets the packet's status (SPLIT, CLASSIFIED, EXTRACTED, RECONCILED, ROUTED) and current_stage
  (split, classify, extract, reconcile, route) and clears error. The stages are the existing ones through the
  packet-level wrappers in pipeline/stages.py; each already deletes its own earlier output (split_packet the
  packet's documents, cascading; extract_document the document's statement pages and rules/llm rows;
  reconcile_document its reconciliation; route_document undecided assignments; classify overwrites), so a re-run
  never duplicates rows. route_packet first deletes the undecided assignments of all the packet's documents, so a
  document that lost its reconciliation loses its stale assignment too.
- Pipeline transactions: one transaction per stage. The stage's writes, the packet status/current_stage and its
  pipeline event commit together. On an exception the stage is rolled back completely, the traceback is logged
  with packet_id, then the packet is set FAILED (current_stage = the stage, error "<stage>: <Type>: <message>")
  with a FAILED event and duration_ms, committed in a fresh transaction; the packet stops and the run goes on.
  This keeps the SQLite write lock to one stage, so UI writes wait at most for the current stage (busy_timeout
  5000), and a worker killed mid-packet (KeyboardInterrupt, any BaseException: the stage rolls back and the
  exception propagates) resumes from the next stage on its next round. process_packet commits and rolls back
  itself, unlike the flush-only stages.
- Events: classify, extract, reconcile and route each write one OK or FAILED event with duration_ms and a short
  message; split_packet keeps writing its own STARTED / OK / FAILED events, and its own FAILED outcome is
  committed as it is (StageRecorded). Heartbeats: packet_id NULL, stage "worker", status heartbeat, the round
  summary as message, one per worker round.
- Stage coverage: extract, reconcile and route run on every document of the packet; the document stages decide
  (extract_document extracts 10-Ks in full and 10-Q / 8-K covers, and clears stale machine rows of the rest;
  reconcile_document gives 10-K a full reconciliation, 10-Q / 8-K an entity-only one, others none;
  route_document routes only reconciled documents). Exhibits therefore end with no reconciliation and no assignment; an unmatched 8-K goes to review.
- Models: load_models(settings) = get_splitter (rules with a WARNING when the model is missing), load_classifier
  and quorum.llm.provider.get_provider, loaded once per run and only when a packet is pending. A missing or
  unusable classifier is a ConfigError (run train-classifier) raised before any packet is touched, never a FAILED
  packet. extract/llm.py's provider_for is gone; extraction and extract-doc use get_provider (LLM_PROVIDER=none,
  the default, means no LLM calls).
- Ingest stage name: a packet that fails its PDF check at ingest gets current_stage "ingest", so every FAILED
  packet names its stage.
- reprocess(settings, engine, packet_id, from_stage): from_stage resets the packet to the status before that
  stage (RECEIVED for split) and clears error, committed first; then the stages run with the same per-stage
  commits. A stage after split needs documents (else ReprocessError); unknown ids raise LookupError. Human
  extractions survive extract (existing rule) and decided assignments survive route; re-splitting deletes the
  documents and so everything under them, human rows and decisions included.
- Worker (quorum.pipeline.worker): run_round(settings, engine, source) = run_ingest (one transaction per email,
  mark_done after its commit; a SourceError is logged and recorded and the round still processes packets) ->
  process_pending (every packet not ROUTED/FAILED, by id, each in its own session) -> export_extractions to
  reports/extractions.xlsx (a failure is only a WARNING) -> heartbeat. run_worker loops with stop.wait(interval);
  the first Ctrl+C sets a stop flag checked before each packet (the current packet finishes, the loop ends), a
  second raises KeyboardInterrupt. Ingest finishes the emails it has already fetched before the flag is seen.
- run_once: quorum.pipeline.orchestrator.run_once(settings=None, source="eml", engine=None, models=None) wraps
  worker.run_once. Every argument has a default: get_settings(), get_engine() (settings.paths.db_path) and the
  .eml folder source (real mail only when asked). The Control page passes engine=<its cached engine>, so "Process
  now" ingests and processes into the database the page shows (QUORUM_UI_DB when set). Emails sent by send-emails
  have no "[DEMO]" subject, so processing them into a demo DB makes it a non-demo DB: the page's reset and
  seed --reset then refuse it, as for any DB holding real emails. Its result's str() is the one-line round
  summary the page shows.
- Pipeline CLI (quorum/cli_pipeline.py, logger "quorum.cli", registered by cli.build_parser): worker --source
  imap|eml --interval 20 [--once]; run-once --source imap|eml; reprocess --packet ID --from-stage
  split|classify|extract|reconcile|route; reset-demo [--yes]. Exit codes: run-once (and worker --once) 0 clean, 1
  when an email was rolled back, the mail source failed or a packet FAILED in the round (packets FAILED at ingest
  are recorded data, not round failures), 2 ConfigError; worker 0 after Ctrl+C, 1 after a second Ctrl+C;
  reprocess 0 when the packet ends ROUTED, 1 when it ends FAILED or the id / stage start is refused; reset-demo 0
  cleared, 1 cancelled.
- reset-demo (quorum.pipeline.reset.reset_pipeline): asks for "yes" (--yes skips; EOF is no). In one transaction
  it deletes pipeline_events (heartbeats included), assignments, field_checks, reconciliations, extractions (human
  included), statement_pages, documents, packets, attachments and emails; companies, sec_filings, xbrl_facts and
  config/analysts.csv are kept. Then it empties inbox_dir and processed_dir (both must be inside data_dir, else
  ConfigError; the folders stay) and logs the rows and files removed. It does not touch eml_outbox_dir or
  packets_dir/sent_log.jsonl, so send-emails still skips packets it already sent.
- SQLite concurrency: make_engine already sets journal_mode=WAL, busy_timeout=5000 and foreign_keys=ON on every
  connection (worker, CLI and the UI's engine), so Streamlit reads while the worker writes.
- results-summary (quorum/cli_results.py, logger "quorum.cli", registered by cli.build_parser; --out, --db):
  writes docs/results.md from whichever of reports/{split_ablation,split_eval,classify_cv,classify_eval,
  extract_eval_train,extract_eval}.json exist (missing = "not run", bad JSON or an unexpected shape is shown as
  such and never stops the page) and from the database opened read-only (mode=ro, a missing file is never
  created): packet status counts, FAILED packets with stage and error, filing_status and field_check status
  counts, assignments per analyst (names from analysts.csv) and queue with open counts. One section per stage,
  out of fold (extraction: train, the tuning set) next to test. Its limitations list is the bullets of a
  dedicated limitations section of docs/decisions.md if there is one, else every bullet holding one of
  cli_results.LIMITATION_MARKERS (only the sentence when the marker is not in the bullet's first sentence), so
  this bullet names no marker. Absolute project-root paths are shown relative. Exit 0 once written (2 for
  ConfigError).
- CI (.github/workflows/ci.yml): push and pull_request, ubuntu-latest, Python 3.12, requirements + pip install -e .,
  ruff check . and pytest -q -rs. Chromium is not installed, so tests/conftest.py skips the browser-marked tests.
