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
