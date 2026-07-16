-- ============================================================
-- FinLens — PostgreSQL + pgvector schema
-- Phase 1: Ingestion Foundation
-- ============================================================

-- Enable the pgvector extension (must come first)
CREATE EXTENSION IF NOT EXISTS vector;

-- Enable UUID generation helper
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ============================================================
-- chunks table
-- Every ingested text block (prose OR table) lives here.
-- Tables are NEVER flattened to plain text — row/column
-- structure is preserved in table_json (JSONB).
-- ============================================================
CREATE TABLE IF NOT EXISTS chunks (
    id           UUID        PRIMARY KEY DEFAULT gen_random_uuid(),

    -- Filing identity
    filing_id    TEXT        NOT NULL,   -- e.g. "AAPL_10K_2023"
    company      TEXT        NOT NULL,   -- e.g. "Apple Inc."

    -- Section classification (zero-shot tagging in Phase 3)
    -- Examples: risk_factors | financial_statements | litigation |
    --           related_party | management_discussion | notes
    section_type TEXT,

    -- Source page in the original PDF (1-indexed)
    page_no      INTEGER,

    -- Dense embedding — sized for bge-large-en-v1.5 (1024-d)
    -- and e5-large-v2 (1024-d). Change dimension if switching models.
    embedding    VECTOR(1024),

    -- Raw text of the chunk (prose blocks or stringified table for FTS)
    raw_text     TEXT        NOT NULL,

    -- TRUE  → this chunk was extracted from a table;
    --         table_json MUST be populated.
    -- FALSE → prose chunk; table_json is NULL.
    is_table     BOOLEAN     NOT NULL DEFAULT FALSE,

    -- Structured table preserved as JSON  ← Rules §2 hard requirement
    -- Schema: { "headers": [...], "rows": [[...], ...] }
    -- NULL for prose chunks.
    table_json   JSONB,

    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Integrity: table chunks must carry their JSON payload
    CONSTRAINT chk_table_json_present
        CHECK (is_table = FALSE OR table_json IS NOT NULL)
);

-- ============================================================
-- Indexes
-- ============================================================

-- ANN index for cosine-distance similarity search (Phase 2+).
-- IVFFlat with lists=100 is a reasonable default for < 1 M rows.
-- Rebuild with higher lists once the corpus is fully ingested.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Exact-match filters used in every retrieval query
CREATE INDEX IF NOT EXISTS idx_chunks_company    ON chunks (company);
CREATE INDEX IF NOT EXISTS idx_chunks_filing_id  ON chunks (filing_id);
CREATE INDEX IF NOT EXISTS idx_chunks_section    ON chunks (section_type);

-- Full-text search baseline (used by BM25 fallback in Phase 3)
CREATE INDEX IF NOT EXISTS idx_chunks_raw_text_fts
    ON chunks
    USING gin (to_tsvector('english', raw_text));

-- ============================================================
-- Verification helper view (used by verify_pgvector.py)
-- ============================================================
CREATE OR REPLACE VIEW v_chunks_summary AS
SELECT
    company,
    filing_id,
    section_type,
    COUNT(*)                                    AS total_chunks,
    SUM(CASE WHEN is_table THEN 1 ELSE 0 END)  AS table_chunks,
    SUM(CASE WHEN NOT is_table THEN 1 ELSE 0 END) AS prose_chunks
FROM chunks
GROUP BY company, filing_id, section_type
ORDER BY company, filing_id, section_type;
