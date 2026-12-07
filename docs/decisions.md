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
