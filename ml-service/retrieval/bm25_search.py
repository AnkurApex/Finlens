"""
FinLens ml-service — retrieval/bm25_search.py

Sparse BM25 retrieval using rank_bm25.

Design decisions:
  - Candidates are fetched dynamically from PostgreSQL filtered by company/filing_id.
    This avoids keeping a separate index in sync and is extremely fast for small datasets.
  - Excludes table chunks if prose_only is True (Phase 3 routes numeric queries to Table Agent).
  - Uses an alphanumeric regex tokenizer (lowercased, alphanumeric words only) for both Corpus
    and Query tokenization to ensure robust keyword matching.
  - Returns a list of dicts with the same schema as ChunkRow but with a 'score' field.
"""

from __future__ import annotations

import logging
import re
import psycopg2
from rank_bm25 import BM25Okapi

from retrieval.pgvector_search import DBSettings

logger = logging.getLogger(__name__)


# ── Tokenizer ─────────────────────────────────────────────────────────────────


def tokenize_text(text: str) -> list[str]:
    """Tokenize text into lowercased alphanumeric words."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


# ── BM25 Retrieval ────────────────────────────────────────────────────────────


def retrieve_bm25_chunks(
    question: str,
    top_k: int = 5,
    company_filter: str | None = None,
    filing_id_filter: str | None = None,
    prose_only: bool = False,
) -> list[dict]:
    """Retrieve top-k chunks from PostgreSQL using BM25.

    Args:
        question:         Natural-language query.
        top_k:            Maximum number of chunks to return.
        company_filter:   Optional exact match on company.
        filing_id_filter: Optional exact match on filing_id.
        prose_only:       Exclude table chunks (is_table = FALSE) if True.

    Returns:
        List of dicts containing chunk metadata and 'score' (BM25 score), sorted descending.
    """
    settings = DBSettings()

    # ── 1. Fetch Candidates ───────────────────────────────────────────────────
    where_clauses: list[str] = []
    params: list = []

    if company_filter:
        where_clauses.append("company = %s")
        params.append(company_filter)

    if filing_id_filter:
        where_clauses.append("filing_id = %s")
        params.append(filing_id_filter)

    if prose_only:
        where_clauses.append("is_table = FALSE")

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    sql = f"""
        SELECT
            id::text AS chunk_id,
            filing_id,
            company,
            section_type,
            page_no,
            raw_text,
            is_table,
            table_json
        FROM chunks
        {where_sql}
    """

    try:
        conn = psycopg2.connect(settings.dsn)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        finally:
            conn.close()
    except Exception as exc:
        logger.error("Failed to fetch candidate chunks for BM25: %s", exc)
        raise

    if not rows:
        logger.info("No candidates found in database for BM25 search.")
        return []

    # ── 2. Build BM25 Index on the Fly ────────────────────────────────────────
    corpus: list[dict] = []
    tokenized_corpus: list[list[str]] = []

    for row in rows:
        chunk_id, filing_id, company, section_type, page_no, raw_text, is_table, table_json = row
        raw_text_str = raw_text or ""
        corpus.append({
            "chunk_id": chunk_id,
            "filing_id": filing_id,
            "company": company,
            "section_type": section_type,
            "page_no": page_no or 0,
            "raw_text": raw_text_str,
            "is_table": bool(is_table),
            "table_json": table_json,
        })
        tokenized_corpus.append(tokenize_text(raw_text_str))

    bm25 = BM25Okapi(tokenized_corpus)

    # ── 3. Score and Rank ─────────────────────────────────────────────────────
    query_tokens = tokenize_text(question)
    scores = bm25.get_scores(query_tokens)

    scored_results: list[dict] = []
    for doc, score in zip(corpus, scores):
        # We only keep chunks that have some match (score > 0)
        if score > 0:
            doc_with_score = doc.copy()
            doc_with_score["score"] = round(float(score), 4)
            scored_results.append(doc_with_score)

    # Sort descending by BM25 score
    scored_results.sort(key=lambda x: x["score"], reverse=True)
    top_results = scored_results[:top_k]

    logger.info(
        "BM25 retrieved %d/%d chunks (top %d returned) for query: %.60r",
        len(scored_results),
        len(rows),
        len(top_results),
        question,
    )

    return top_results
