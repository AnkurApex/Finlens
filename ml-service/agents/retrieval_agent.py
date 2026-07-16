"""
FinLens ml-service — agents/retrieval_agent.py

Retrieval Agent: retrieves documents from PostgreSQL using dense vector search,
sparse BM25, or hybrid search fused via RRF.

Scope for Phase 3B:
  - Supports 'dense', 'sparse', and 'hybrid' search modes.
  - Supports company_filter and filing_id_filter.
  - Implements entity isolation for comparison queries: if multiple company
    entities are detected, it makes separate parallel/sequential calls per company
    and combines the results.
  - Never generates final answer prose.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from agents.schemas import AgentState, RetrievalInput, RetrievalOutput
from retrieval.bm25_search import retrieve_bm25_chunks
from retrieval.hybrid_search import retrieve_hybrid_chunks
from retrieval.pgvector_search import ChunkRow, retrieve_chunks

logger = logging.getLogger(__name__)


# ── Entity Matching List ──────────────────────────────────────────────────────

# Common financial/tech entity nicknames and their canonical DB names (if known).
# This is combined with dynamic SELECT DISTINCT company queries from the database.
_KNOWN_COMPANY_NICKNAMES: dict[str, str] = {
    "apple": "Apple Inc.",
    "microsoft": "Microsoft Corp.",
    "msft": "Microsoft Corp.",
    "google": "Alphabet Inc.",
    "alphabet": "Alphabet Inc.",
    "goog": "Alphabet Inc.",
    "tesla": "Tesla Inc.",
    "tsla": "Tesla Inc.",
    "meta": "Meta Platforms, Inc.",
    "amazon": "Amazon.com, Inc.",
    "amzn": "Amazon.com, Inc.",
    "netflix": "Netflix, Inc.",
    "nflx": "Netflix, Inc.",
    "nvidia": "NVIDIA Corp.",
    "nvda": "NVIDIA Corp.",
}


def _get_database_companies() -> list[str]:
    """Fetch distinct company names currently present in the chunks database."""
    from retrieval.pgvector_search import DBSettings
    import psycopg2

    settings = DBSettings()
    try:
        conn = psycopg2.connect(settings.dsn)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT DISTINCT company FROM chunks;")
                rows = cur.fetchall()
                return [row[0] for row in rows if row[0]]
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("Could not fetch database companies for matching: %s", exc)
        return []


def detect_companies_in_query(question: str) -> list[str]:
    """Detect company entities referenced in the query.

    Matches against:
      1. Canonical company names in the DB (case-insensitive substring/word match).
      2. Known common nicknames (e.g. 'Apple', 'Microsoft').

    Returns:
        List of matching canonical company names or matched nicknames.
    """
    question_lower = question.lower()
    detected: set[str] = set()

    # 1. Match against known nicknames
    for nick, canonical in _KNOWN_COMPANY_NICKNAMES.items():
        if re.search(rf"\b{re.escape(nick)}\b", question_lower):
            detected.add(canonical)

    # 2. Match against actual database companies
    db_companies = _get_database_companies()
    for company in db_companies:
        company_lower = company.lower()
        # Extract main words (ignore common suffixes)
        words = [
            w for w in re.split(r"\W+", company_lower)
            if w and w not in {"inc", "corp", "corporation", "ltd", "co", "incorporated"}
        ]
        for w in words:
            if len(w) > 2 and re.search(rf"\b{re.escape(w)}\b", question_lower):
                detected.add(company)
                break

    return sorted(list(detected))


# ── Retrieval Functions ───────────────────────────────────────────────────────


def execute_retrieval(
    question: str,
    company: str | None = None,
    filing_id: str | None = None,
    top_k: int = 5,
    min_similarity: float = 0.40,
    search_mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
    prose_only: bool = False,
) -> list[dict]:
    """Execute raw retrieval based on search_mode.

    Args:
        question:         Query text.
        company:          Company filter.
        filing_id:        Filing ID filter.
        top_k:            Count of results.
        min_similarity:   Similarity threshold (dense only).
        search_mode:      Engine to use.
        prose_only:       Exclude tables.

    Returns:
        List of dicts representing retrieved chunks.
    """
    if search_mode == "dense":
        rows = retrieve_chunks(
            question=question,
            top_k=top_k,
            company_filter=company,
            filing_id_filter=filing_id,
            min_similarity=min_similarity,
            prose_only=prose_only,
        )
        # Convert ChunkRow to dict
        return [
            {
                "chunk_id": r.chunk_id,
                "filing_id": r.filing_id,
                "company": r.company,
                "section_type": r.section_type,
                "page_no": r.page_no,
                "raw_text": r.raw_text,
                "is_table": r.is_table,
                "table_json": r.table_json,
                "dense_score": r.similarity,
                "bm25_score": None,
                "rrf_score": r.similarity,
            }
            for r in rows
        ]

    elif search_mode == "sparse":
        results = retrieve_bm25_chunks(
            question=question,
            top_k=top_k,
            company_filter=company,
            filing_id_filter=filing_id,
            prose_only=prose_only,
        )
        return [
            {
                "chunk_id": r["chunk_id"],
                "filing_id": r["filing_id"],
                "company": r["company"],
                "section_type": r["section_type"],
                "page_no": r["page_no"],
                "raw_text": r["raw_text"],
                "is_table": r["is_table"],
                "table_json": r["table_json"],
                "dense_score": None,
                "bm25_score": r["score"],
                "rrf_score": r["score"],
            }
            for r in results
        ]

    else:  # hybrid
        return retrieve_hybrid_chunks(
            question=question,
            top_k=top_k,
            company_filter=company,
            filing_id_filter=filing_id,
            min_similarity=min_similarity,
            prose_only=prose_only,
        )


def retrieve_hybrid(
    question: str,
    company: str | None = None,
    filing_id: str | None = None,
    top_k: int = 5,
    min_similarity: float = 0.40,
) -> list[dict]:
    """Exposed standalone function for hybrid retrieval (Phase 3B verification)."""
    return execute_retrieval(
        question=question,
        company=company,
        filing_id=filing_id,
        top_k=top_k,
        min_similarity=min_similarity,
        search_mode="hybrid",
    )


# ── LangGraph Node Function ───────────────────────────────────────────────────


def run_retrieval(state: AgentState) -> dict[str, Any]:
    """LangGraph node function for the Retrieval Agent.

    Supports:
      - Normal query types: runs single retrieval (dense/sparse/hybrid).
      - Comparison query types: checks for multiple companies in the query and,
        if found, executes a separate retrieval per company and merges the results.

    Args:
        state: Shared LangGraph state.

    Returns:
        Partial AgentState updates: {"retrieved_chunks": [...], "search_mode": ...}
    """
    question = state.get("question", "")
    company = state.get("company")
    filing_id = state.get("filing_id")
    top_k = state.get("top_k", 5)
    min_similarity = state.get("min_similarity", 0.40)
    search_mode = state.get("search_mode", "hybrid")
    query_type = state.get("query_type", "factual")

    # Retrieve table chunks only if query_type is numeric (for Table Agent)
    prose_only = (query_type != "numeric")

    # Validate input schema
    RetrievalInput(
        question=question,
        company=company,
        filing_id=filing_id,
        top_k=top_k,
        min_similarity=min_similarity,
        search_mode=search_mode,
    )

    reason: str | None = None
    chunks: list[dict] = []

    # ── 1. Comparison Entity Isolation ────────────────────────────────────────
    if query_type == "comparison" and not company:
        # Detect target entities in comparison query
        entities = detect_companies_in_query(question)
        if len(entities) >= 2:
            logger.info("Comparison query detected multiple entities: %s", entities)
            # Fetch separate results per company
            merged_chunks: dict[str, dict] = {}
            for ent in entities:
                ent_chunks = execute_retrieval(
                    question=question,
                    company=ent,
                    filing_id=filing_id,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    search_mode=search_mode,
                    prose_only=prose_only,
                )
                for c in ent_chunks:
                    merged_chunks[c["chunk_id"]] = c

            # Convert merged dict to list and sort by fused score
            chunks = list(merged_chunks.values())
            # For hybrid we sort by rrf_score, otherwise by dense_score or bm25_score
            score_key = "rrf_score" if search_mode == "hybrid" else ("dense_score" if search_mode == "dense" else "bm25_score")
            chunks.sort(key=lambda x: x.get(score_key) or 0.0, reverse=True)
            chunks = chunks[:top_k]

            reason = f"Executed separate retrievals for entities: {entities}"
        else:
            # Fall back to normal single retrieval
            chunks = execute_retrieval(
                question=question,
                company=company,
                filing_id=filing_id,
                top_k=top_k,
                min_similarity=min_similarity,
                search_mode=search_mode,
                prose_only=prose_only,
            )
            reason = "Comparison query fallback to single retrieval (insufficient entities found)."
    else:
        # ── 2. Standard Query Path ────────────────────────────────────────────
        chunks = execute_retrieval(
            question=question,
            company=company,
            filing_id=filing_id,
            top_k=top_k,
            min_similarity=min_similarity,
            search_mode=search_mode,
            prose_only=prose_only,
        )

    # Validate output schema
    output = RetrievalOutput(
        retrieved_chunks=chunks,
        search_mode=search_mode,
        reason=reason,
    )

    logger.info(
        "RetrievalAgent: search_mode=%s query_type=%s retrieved %d chunks (reason=%s)",
        search_mode,
        query_type,
        len(chunks),
        reason,
    )

    return {
        "retrieved_chunks": output.retrieved_chunks,
        "search_mode": search_mode,
    }
