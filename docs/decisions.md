# Quorum design decisions

## Decisions
- xbrl_facts uniqueness: unique index on (cik, concept, unit, COALESCE(start, ''), end, accn) because SQLite treats
  NULLs as distinct; sync_facts replaces a company's facts with delete-then-insert in one transaction.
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
  (ok | skipped_too_long | failed), error; full rewrite without --only, merged with it (unknown ticker =
  UniverseError). PDFs go to pdf_dir/<accession>/<seq:03d>_<TYPE>.pdf, written atomically; a PDF on disk
  that opens with >= 1 page is reused, failed rows are retried. Exhibits over max_exhibit_pages are
  skipped_too_long (PDF kept on disk); main documents never are. One failed document never stops the run;
  a browser that cannot start does.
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
