# Quorum design decisions

## Decisions
- xbrl_facts uniqueness: unique index on (cik, concept, unit, COALESCE(start, ''), end, accn) because SQLite treats
  NULLs as distinct; sync_facts replaces a company's facts with delete-then-insert in one transaction.
