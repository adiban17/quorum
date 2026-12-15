# Quorum results

Generated 2026-12-15T07:30:56+00:00 by `python -m quorum.cli results-summary` from the evaluation reports and the pipeline database. Out-of-fold numbers chose every model, variant and threshold; test numbers come from one run after that and changed nothing. Do not edit by hand: re-run the command.

## Headline

| stage | out of fold / train | test |
| --- | --- | --- |
| Split (boundary F1, recommended method) | 0.970 | 0.918 |
| Classify (macro-F1) | 0.981 | 0.990 |
| Extract (mean field accuracy) | 0.966 | 0.798 |

## 1. Split (page boundaries)

### Out of fold (train companies, grouped by company)

Source: `reports/split_ablation.json` (`train-splitter`).

5 company folds, 142 packets scored out of fold, 23 cross-fold bundles left out. Chosen variant **c_balanced**, pairwise threshold 0.85, hybrid veto 0.50 / strong 0.99; recommended method **pairwise**.

Variants (each tunes its own threshold on OOF scores):

| variant | features | threshold | precision | recall | F1 | exact | chosen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 19 | 0.29 | 0.972 | 0.964 | 0.968 | 0.938 |  |
| a_no_company | 17 | 0.59 | 0.972 | 0.960 | 0.966 | 0.933 |  |
| b_context | 21 | 0.26 | 0.966 | 0.964 | 0.965 | 0.933 |  |
| c_balanced | 19 | 0.85 | 0.980 | 0.961 | 0.970 | 0.940 | yes |
| d_no_style | 17 | 0.90 | 0.950 | 0.948 | 0.949 | 0.896 |  |

Methods, out of fold:

| method | packets | precision | recall | F1 | exact |
| --- | --- | --- | --- | --- | --- |
| rules | 142 | 0.869 | 0.959 | 0.912 | 0.875 |
| pairwise | 142 | 0.980 | 0.961 | 0.970 | 0.940 |
| hybrid | 142 | 0.976 | 0.962 | 0.969 | 0.938 |

By packet kind, out of fold:

| method | kind | packets | precision | recall | F1 | exact |
| --- | --- | --- | --- | --- | --- | --- |
| rules | full | 119 | 0.871 | 0.960 | 0.913 | 0.874 |
| rules | bundle | 4 | 0.600 | 0.750 | 0.667 | 0.750 |
| rules | single | 19 | 1.000 | 1.000 | 1.000 | 1.000 |
| pairwise | full | 119 | 0.980 | 0.962 | 0.971 | 0.940 |
| pairwise | bundle | 4 | 1.000 | 0.750 | 0.857 | 0.750 |
| pairwise | single | 19 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | full | 119 | 0.976 | 0.962 | 0.969 | 0.936 |
| hybrid | bundle | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | single | 19 | 1.000 | 1.000 | 1.000 | 1.000 |

### Test (held-out companies, run once)

Source: `reports/split_eval.json` (`eval-split`).

59 test packets, 0 unreadable. Seconds per packet count predict_starts only.

| method | packets | precision | recall | F1 | exact | s/packet |
| --- | --- | --- | --- | --- | --- | --- |
| rules | 59 | 0.833 | 0.919 | 0.874 | 0.779 | 0.0123 |
| pairwise | 59 | 0.935 | 0.901 | 0.918 | 0.852 | 0.0455 |
| hybrid | 59 | 0.941 | 0.886 | 0.913 | 0.831 | 0.0570 |

By packet kind, test:

| method | kind | packets | precision | recall | F1 | exact |
| --- | --- | --- | --- | --- | --- | --- |
| rules | full | 40 | 0.851 | 0.929 | 0.888 | 0.798 |
| rules | bundle | 13 | 0.640 | 0.800 | 0.711 | 0.576 |
| rules | single | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| pairwise | full | 40 | 0.942 | 0.909 | 0.925 | 0.870 |
| pairwise | bundle | 13 | 0.842 | 0.800 | 0.821 | 0.667 |
| pairwise | single | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | full | 40 | 0.950 | 0.897 | 0.922 | 0.853 |
| hybrid | bundle | 13 | 0.833 | 0.750 | 0.789 | 0.606 |
| hybrid | single | 6 | 1.000 | 1.000 | 1.000 | 1.000 |

## 2. Classify (document type)

### Out of fold (train companies, grouped by company)

Source: `reports/classify_cv.json` (`train-classifier`).

990 train documents from 30 companies (60 duplicates dropped), 5 company folds; C = 1.0 chosen by OOF macro-F1.

| documents | accuracy | macro-F1 | share below 0.6 | acc. confident | acc. below 0.6 |
| --- | --- | --- | --- | --- | --- |
| 990 | 0.992 | 0.981 | 0.083 | 0.999 | 0.915 |

| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| 10-K | 1.000 | 0.966 | 0.983 | 59 |
| 10-Q | 0.968 | 1.000 | 0.984 | 60 |
| 8-K | 1.000 | 1.000 | 1.000 | 13 |
| EX-10 | 0.992 | 1.000 | 0.996 | 124 |
| EX-21 | 0.951 | 1.000 | 0.975 | 58 |
| EX-23 | 1.000 | 1.000 | 1.000 | 72 |
| EX-31 | 1.000 | 1.000 | 1.000 | 278 |
| EX-32 | 1.000 | 1.000 | 1.000 | 216 |
| EX-99 | 1.000 | 0.808 | 0.894 | 26 |
| OTHER | 0.977 | 0.988 | 0.982 | 84 |

Top confusions (true -> predicted): EX-99 -> EX-21 (3), 10-K -> 10-Q (2), EX-99 -> OTHER (2), OTHER -> EX-10 (1).

### Test (held-out companies, run once)

Source: `reports/classify_eval.json` (`eval-classify`).

Model trained 2026-12-14T20:29:24+00:00, C = 1.0; 0 unreadable packets. True boundaries, so this measures the classifier alone.

| documents | accuracy | macro-F1 | share below 0.6 | acc. confident | acc. below 0.6 |
| --- | --- | --- | --- | --- | --- |
| 300 | 0.993 | 0.990 | 0.070 | 0.996 | 0.952 |

| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| 10-K | 1.000 | 0.950 | 0.974 | 20 |
| 10-Q | 0.952 | 1.000 | 0.976 | 20 |
| 8-K | 1.000 | 1.000 | 1.000 | 6 |
| EX-10 | 0.977 | 1.000 | 0.989 | 43 |
| EX-21 | 1.000 | 1.000 | 1.000 | 20 |
| EX-23 | 1.000 | 1.000 | 1.000 | 18 |
| EX-31 | 1.000 | 1.000 | 1.000 | 72 |
| EX-32 | 1.000 | 1.000 | 1.000 | 66 |
| EX-99 | 1.000 | 0.923 | 0.960 | 13 |
| OTHER | 1.000 | 1.000 | 1.000 | 22 |

Top confusions (true -> predicted): 10-K -> 10-Q (1), EX-99 -> EX-10 (1).

## 3. Extract (10-K fields vs SEC XBRL)

Extraction is rules, so there is no fitted model to score out of fold: the train split is the tuning set.

### Train (tuning set)

Source: `reports/extract_eval_train.json` (`eval-extract --split train`).

59 train 10-Ks, 59 evaluated, 0 errors. Accuracy = MATCH / (MATCH + MISMATCH + NOT_EXTRACTED); NOT_IN_SEC is left out.

| field | match | mismatch | not extracted | not in SEC | accuracy | miss: page finder | miss: row matching |
| --- | --- | --- | --- | --- | --- | --- | --- |
| revenue | 50 | 8 | 0 | 1 | 0.862 | 6 | 2 |
| net_income | 58 | 0 | 0 | 1 | 1.000 | 0 | 0 |
| eps_diluted | 56 | 0 | 0 | 3 | 1.000 | 0 | 0 |
| total_assets | 58 | 0 | 0 | 1 | 1.000 | 0 | 0 |
| cash_and_equivalents | 54 | 2 | 2 | 1 | 0.931 | 4 | 0 |
| operating_cash_flow | 58 | 0 | 0 | 1 | 1.000 | 0 | 0 |

Cover fields:

| field | correct | total | accuracy |
| --- | --- | --- | --- |
| company_name | 59 | 59 | 1.000 |
| form_type | 59 | 59 | 1.000 |
| period_end | 59 | 59 | 1.000 |

### Test (held-out companies, run once)

Source: `reports/extract_eval.json` (`eval-extract --split test`).

20 test 10-Ks, 20 evaluated, 0 errors. Accuracy = MATCH / (MATCH + MISMATCH + NOT_EXTRACTED); NOT_IN_SEC is left out.

| field | match | mismatch | not extracted | not in SEC | accuracy | miss: page finder | miss: row matching |
| --- | --- | --- | --- | --- | --- | --- | --- |
| revenue | 16 | 0 | 4 | 0 | 0.800 | 4 | 0 |
| net_income | 15 | 0 | 5 | 0 | 0.750 | 4 | 1 |
| eps_diluted | 16 | 0 | 4 | 0 | 0.800 | 4 | 0 |
| total_assets | 18 | 0 | 2 | 0 | 0.900 | 2 | 0 |
| cash_and_equivalents | 16 | 0 | 2 | 2 | 0.889 | 2 | 0 |
| operating_cash_flow | 13 | 0 | 7 | 0 | 0.650 | 2 | 5 |

Cover fields:

| field | correct | total | accuracy |
| --- | --- | --- | --- |
| company_name | 18 | 20 | 0.900 |
| form_type | 18 | 20 | 0.900 |
| period_end | 20 | 20 | 1.000 |

## 4. Pipeline run (reconcile and route)

Database: `data/quorum.db` (opened read-only).

Packets by status (15 in all):

| status | packets |
| --- | --- |
| RECEIVED | 0 |
| SPLIT | 0 |
| CLASSIFIED | 0 |
| EXTRACTED | 0 |
| RECONCILED | 0 |
| ROUTED | 14 |
| FAILED | 1 |

FAILED packets:

| packet | attachment | stage | error |
| --- | --- | --- | --- |
| 10 | filings_batch_919.pdf | ingest | PDF has 446 pages, over the limit of max_pdf_pages=400 |

Reconciliations by filing_status:

| filing_status | documents |
| --- | --- |
| VERIFIED | 0 |
| PARTIAL | 3 |
| MISMATCH | 0 |
| UNMATCHED_ENTITY | 1 |
| NEEDS_REVIEW | 0 |
| NOT_APPLICABLE | 4 |

Field checks by status:

| status | field checks |
| --- | --- |
| MATCH | 6 |
| MISMATCH | 0 |
| NOT_IN_SEC | 0 |
| NOT_EXTRACTED | 12 |

Assignments by analyst and queue (open = no decision yet):

| analyst | id | queue | assignments | open |
| --- | --- | --- | --- | --- |
| Grace Whitfield | an07 | review | 1 | 1 |
| Omar Haddad | an08 | review | 1 | 1 |
| Elena Varga | an09 | review | 1 | 1 |
| Sofia Marin | an11 | review | 5 | 5 |

Per queue: auto_cleared 0, review 8.

## Known limitations

From [decisions.md](decisions.md).

- Footer number (footer_page_number, footer_prefix): Known limit: a page whose last line is a bare small number (a table value) reads it as a page number.
- Known limitations of the frozen splitter: exhibits with no text label on their first page (MRK award terms, NVDA grant notices, COP's logo-only exhibit first pages), where only the other cues or the pairwise model can find the start; INTC's non-standard 10-K layout; and in exhibit-index pages, a wrapped line that starts with "Exhibit 4.6 to PepsiCo, Inc.'s Current Report ..." is read as an exhibit header (round-5 OOF: 3 false starts in pkt_0129). Recorded, not fixed, because the splitter is frozen.
- Remaining train misses after tuning (not fixed; none is a general extraction cause): XBRL concept differs from the printed total: AXP revenue (Revenues = non-interest revenues, printed total is net of interest expense), BLK, DUK and NEE revenue (the first matching concept is a narrower revenue figure); CVX cash and JPM cash (the XBRL value is a cash figure printed only on the cash flow statement or not at all). Label conflict: CVX's XBRL revenue is "Total Revenues and Other Income" while PSX's is "Sales and other operating revenues" on the same layout; label order keeps the component first (PSX right, CVX wrong). These belong to Phase 7's concept order or per-company review, not to row matching.
