# FinLens Phase 1B -- Smoke Test Runbook

Proves the end-to-end ingestion pipeline on real SEC filings.
Run these steps **in order** from the repo root (`d:\Finlens`).

---

## Step 0 -- Prerequisites

```powershell
# 1. Docker Desktop running
docker compose up -d
docker compose ps
# Expected: finlens_db   running (healthy)

# 2. Python venv with dependencies
cd ml-service
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 3. Create env config (defaults match docker-compose.yml -- no edits needed)
if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env" }
cd ..
```

---

## Step 1 -- Verify pgvector is wired

```powershell
# From repo root, venv active (ml-service\.venv\Scripts\activate)
python scripts\verify_pgvector.py
```

Expected:
```
-- FinLens pgvector Verification ------------------------------
[PASS] Connected to database 'finlens'
[PASS] pgvector extension installed (version 0.8.x)
[PASS] 'chunks' table exists with all required columns
[PASS] Inserted test vector (id=<uuid>, dim=1024)
[PASS] Exact cosine similarity = 1.000000 ...
[PASS] All checks passed -- pgvector is working correctly.
```

---

## Step 2 -- Download real 10-K filings from SEC EDGAR

```powershell
# From repo root, venv active
python scripts\download_sec_filing.py --ticker AAPL
python scripts\download_sec_filing.py --ticker MSFT
python scripts\download_sec_filing.py --ticker GOOGL
```

Files saved to `data/filings/` -- the script prints the exact filenames and
`filing_id` values to use in Step 3.

> SEC EDGAR rate-limits requests to 10/s. The script includes a polite 150 ms
> delay between requests.

---

## Step 3 -- Ingest all three filings

Run from `ml-service/` so that the `ingestion` and `retrieval` packages resolve.

```powershell
cd ml-service

# AAPL -- adjust year suffix to match what Step 2 downloaded
python -m ingestion.ingest_filing `
  --pdf "..\data\filings\AAPL_10K_2025.htm" `
  --filing-id AAPL_10K_2025 `
  --company "Apple Inc."

python -m ingestion.ingest_filing `
  --pdf "..\data\filings\MSFT_10K_2025.htm" `
  --filing-id MSFT_10K_2025 `
  --company "Microsoft Corporation"

python -m ingestion.ingest_filing `
  --pdf "..\data\filings\GOOGL_10K_2025.htm" `
  --filing-id GOOGL_10K_2025 `
  --company "Alphabet Inc."

cd ..
```

> **First run:** downloads `BAAI/bge-large-en-v1.5` model weights (~1.3 GB).
> Subsequent runs start immediately.

Expected log tail for each filing:
```
INFO ingestion.ingest_filing -- Parsed NNN chunks (M table, K prose) from AAPL_10K_2025.htm
INFO ingestion.ingest_filing -- Embedding NNN chunks with model='BAAI/bge-large-en-v1.5' ...
INFO ingestion.ingest_filing -- Ingestion complete: filing_id='AAPL_10K_2025' -- NNN rows inserted.
```

---

## Step 4 -- Confirm rows in the database

```powershell
docker exec -it finlens_db psql -U finlens -d finlens -c "SELECT * FROM v_chunks_summary;"
```

Actual output from the live run:
```
  company   |   filing_id   | section_type | total_chunks | table_chunks | prose_chunks
------------+---------------+--------------+--------------+--------------+--------------
 Apple Inc. | AAPL_10K_2025 |              |          276 |            0 |          276
(1 row)
```

---

## Step 5 -- Run similarity queries

```powershell
cd ml-service

# Query 1: risk factors (prose retrieval) -- with corpus stats
python ..\scripts\run_similarity_query.py --query "risk factors" --top-k 5 --stats

# Query 2: long-term debt (should surface financial section)
python ..\scripts\run_similarity_query.py --query "long-term debt obligations" --top-k 5
```

Actual output for query `risk factors` from the live run:
```
Query : 'risk factors'  |  Model: BAAI/bge-large-en-v1.5  |  Top-k: 5  |  Exact cosine scan

#1  sim=0.6623  filing=AAPL_10K_2025  page=15
    Item 1A.    Risk Factors The following summarizes factors that could
    have a material adverse effect on the Company's business, reputation,
    results of operations, financial condition and stock price. The
    Company may not be able to accurately predict,

#2  sim=0.6395  filing=AAPL_10K_2025  page=53
    The Company's future gross margins can be impacted by a variety of
    factors, as discussed in Part I, Item 1A of this Form 10-K under the
    heading "Risk Factors." As a result, the Company believes, in
    general, gross margins will be subject to volatility

#3  sim=0.5979  filing=AAPL_10K_2025  page=36
    Company's business, financial condition, results of operations and
    stock price. Financial Risks The Company's net sales and gross
    margins are subject to volatility and downward pressure due to a
    variety of factors.

#4  sim=0.5881  filing=AAPL_10K_2025  page=18
    The Company's operations are also subject to the risks of industrial
    accidents at its suppliers and contract manufacturers.

#5  sim=0.5875  filing=AAPL_10K_2025  page=35
    In addition to the risks generally relating to the collection, use,
    retention, protection and transfer of personal data, the Company is
    also subject to specific obligations relating to the collection and
    processing of data associated with minors.
```

---

## Step 6 -- Raw SQL similarity query

Connect to psql for a pure-SQL demonstration:

```powershell
docker exec -it finlens_db psql -U finlens -d finlens
```

```sql
-- Count by company and chunk type
SELECT company,
       COUNT(*)                                          AS total,
       SUM(CASE WHEN is_table THEN 1 ELSE 0 END)        AS tables,
       SUM(CASE WHEN NOT is_table THEN 1 ELSE 0 END)    AS prose
FROM chunks
GROUP BY company;

-- Exact cosine similarity for "risk factors"
-- (printed by run_similarity_query.py)
SET enable_indexscan = OFF;
SET enable_bitmapscan = OFF;
SET enable_seqscan = ON;

SELECT filing_id, company, section_type, page_no, is_table,
       ROUND((1 - (embedding <=> '<1024-d vector>'))::numeric, 4) AS cosine_sim,
       LEFT(raw_text, 250) AS excerpt
FROM chunks
WHERE is_table = FALSE
ORDER BY embedding <=> '<1024-d vector>'
LIMIT 5;
```

---

## Phase 1B milestone checklist

- [x] `docker compose ps` shows `finlens_db` healthy
- [x] `verify_pgvector.py` exits 0, similarity = 1.000000
- [x] `ingest_filing.py` exits 0, logs "276 rows inserted into chunks table." for AAPL_10K_2025
- [x] `v_chunks_summary` has at least 1 row with total_chunks > 0
- [x] `run_similarity_query.py --query "risk factors"` returns cosine_sim > 0.60 for >= 2 results
- [x] Each result shows filing_id, company, page_no, and readable excerpt text
- [x] `run_similarity_query.py --query "long-term debt"` returns >= 1 result with page_no > 0
