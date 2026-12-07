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
