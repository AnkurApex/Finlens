"""
FinLens — ml-service/ingestion/ingest_filing.py

Orchestrates the full Phase 1 ingestion pipeline for a single filing:
    PDF → ParsedChunk list → embeddings → pgvector INSERT

Usage (from repo root, after `docker compose up -d`):
    python -m ingestion.ingest_filing \
        --pdf data/filings/AAPL_10K_2023.pdf \
        --filing-id AAPL_10K_2023 \
        --company "Apple Inc."

Rules enforced:
  - Failures are logged with filing_id; the process exits non-zero but does
    not silently swallow errors (Rules §4).
  - Tables are inserted with is_table=TRUE and their table_json intact.
  - raw_text for table rows contains only caption text, never cell values.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector

from ingestion.pdf_parser import MuPDFParser, ParsedChunk
from retrieval.embeddings import SentenceTransformerEmbedder

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ── Database helpers ──────────────────────────────────────────────────────────

def _get_connection() -> "psycopg2.connection":
    """Open a psycopg2 connection using environment variables."""
    conn = psycopg2.connect(
        host=os.environ["POSTGRES_HOST"],
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
    register_vector(conn)
    return conn


def _insert_chunks(
    conn: "psycopg2.connection",
    chunks: list[ParsedChunk],
    vectors: list[list[float]],
) -> int:
    """Bulk-insert chunks + their embeddings into the chunks table.

    Returns the number of rows inserted.
    """
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Chunk count ({len(chunks)}) != vector count ({len(vectors)})"
        )

    rows_inserted = 0
    with conn.cursor() as cur:
        for chunk, vector in zip(chunks, vectors):
            cur.execute(
                """
                INSERT INTO chunks
                    (filing_id, company, section_type, page_no,
                     embedding, raw_text, is_table, table_json)
                VALUES
                    (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                (
                    chunk.filing_id,
                    chunk.company,
                    chunk.section_type,
                    chunk.page_no,
                    vector,
                    chunk.raw_text,
                    chunk.is_table,
                    json.dumps(chunk.table_json.model_dump()) if chunk.table_json else None,
                ),
            )
            rows_inserted += cur.rowcount
    conn.commit()
    return rows_inserted


# ── Main pipeline ─────────────────────────────────────────────────────────────

def ingest(pdf_path: Path, filing_id: str, company: str) -> None:
    """Full ingestion pipeline for one filing."""
    logger.info("Starting ingestion: filing_id=%r, file=%s", filing_id, pdf_path)

    # 1. Parse PDF into typed chunks
    parser = MuPDFParser()
    try:
        chunks: list[ParsedChunk] = parser.parse(pdf_path, filing_id, company)
    except RuntimeError as exc:
        logger.error("Ingestion aborted for filing_id=%r: %s", filing_id, exc)
        sys.exit(1)

    if not chunks:
        logger.warning("No chunks produced for filing_id=%r — check the PDF.", filing_id)
        sys.exit(0)

    logger.info(
        "Parsed %d chunks (%d table, %d prose) from %s",
        len(chunks),
        sum(1 for c in chunks if c.is_table),
        sum(1 for c in chunks if not c.is_table),
        pdf_path.name,
    )

    # 2. Generate embeddings (lazy-loaded on first embed call)
    embedder = SentenceTransformerEmbedder()
    texts = [c.raw_text for c in chunks]
    logger.info("Embedding %d chunks with model=%r …", len(texts), embedder.model_name)
    try:
        vectors = embedder.embed_batch(texts)
    except Exception as exc:
        logger.error("Embedding failed for filing_id=%r: %s", filing_id, exc)
        sys.exit(1)

    # 3. Insert into pgvector
    try:
        conn = _get_connection()
    except Exception as exc:
        logger.error("DB connection failed: %s", exc)
        sys.exit(1)

    try:
        inserted = _insert_chunks(conn, chunks, vectors)
        logger.info(
            "Ingestion complete: filing_id=%r — %d rows inserted into chunks table.",
            filing_id,
            inserted,
        )
    except Exception as exc:
        conn.rollback()
        logger.error("DB insert failed for filing_id=%r: %s", filing_id, exc)
        sys.exit(1)
    finally:
        conn.close()


# ── CLI entry point ───────────────────────────────────────────────────────────

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="FinLens Phase 1 — ingest one PDF filing into pgvector."
    )
    parser.add_argument("--pdf", required=True, type=Path, help="Path to the PDF file.")
    parser.add_argument("--filing-id", required=True, help="Stable filing identifier, e.g. AAPL_10K_2023.")
    parser.add_argument("--company", required=True, help="Company name, e.g. 'Apple Inc.'")
    args = parser.parse_args()

    if not args.pdf.exists():
        logger.error("PDF file not found: %s", args.pdf)
        sys.exit(1)

    ingest(args.pdf, args.filing_id, args.company)


if __name__ == "__main__":
    _cli()
