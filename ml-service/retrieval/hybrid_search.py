"""
FinLens ml-service — retrieval/hybrid_search.py

Hybrid dense + sparse retrieval fused via Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import logging
from typing import Any

from retrieval.bm25_search import retrieve_bm25_chunks
from retrieval.pgvector_search import retrieve_chunks

logger = logging.getLogger(__name__)

# Reciprocal Rank Fusion constant
RRF_K: int = 60


def retrieve_hybrid_chunks(
    question: str,
    top_k: int = 5,
    company_filter: str | None = None,
    filing_id_filter: str | None = None,
    min_similarity: float = 0.40,
    prose_only: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks using dense vector + sparse BM25 search, fused via RRF.

    Args:
        question:         Natural-language query.
        top_k:            Number of fused results to return.
        company_filter:   Optional exact match on company.
        filing_id_filter: Optional exact match on filing_id.
        min_similarity:   Cosine similarity threshold for the dense leg.
        prose_only:       Exclude table chunks if True.

    Returns:
        List of dicts representing fused chunks, sorted by rrf_score descending.
    """
    # Fetch a larger candidate set to ensure good rank overlap
    candidate_k = max(top_k * 4, 50)

    # 1. Retrieve Dense Candidates (pgvector)
    try:
        dense_rows = retrieve_chunks(
            question=question,
            top_k=candidate_k,
            company_filter=company_filter,
            filing_id_filter=filing_id_filter,
            min_similarity=min_similarity,
            prose_only=prose_only,
        )
    except Exception as exc:
        logger.error("Dense retrieval failed during hybrid search: %s", exc)
        dense_rows = []

    # 2. Retrieve Sparse Candidates (BM25)
    try:
        sparse_rows = retrieve_bm25_chunks(
            question=question,
            top_k=candidate_k,
            company_filter=company_filter,
            filing_id_filter=filing_id_filter,
            prose_only=prose_only,
        )
    except Exception as exc:
        logger.error("Sparse BM25 retrieval failed during hybrid search: %s", exc)
        sparse_rows = []

    # If both legs returned nothing, return an empty list
    if not dense_rows and not sparse_rows:
        logger.warning("Both dense and sparse retrieval returned zero results.")
        return []

    # 3. Fuse Rankings using Reciprocal Rank Fusion (RRF)
    # Map chunk_id to its fused record and scores
    fused_map: dict[str, dict[str, Any]] = {}

    # Helper to init or update map entry
    def get_or_create_entry(chunk_id: str, source_row: Any) -> dict[str, Any]:
        if chunk_id not in fused_map:
            # Check if source_row is ChunkRow (object) or dict
            is_obj = not isinstance(source_row, dict)
            fused_map[chunk_id] = {
                "chunk_id": chunk_id,
                "filing_id": source_row.filing_id if is_obj else source_row["filing_id"],
                "company": source_row.company if is_obj else source_row["company"],
                "section_type": source_row.section_type if is_obj else source_row.get("section_type"),
                "page_no": source_row.page_no if is_obj else source_row["page_no"],
                "raw_text": source_row.raw_text if is_obj else source_row["raw_text"],
                "is_table": source_row.is_table if is_obj else source_row["is_table"],
                "table_json": source_row.table_json if is_obj else source_row.get("table_json"),
                "dense_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            }
        return fused_map[chunk_id]

    # Process Dense Leg
    for idx, d_row in enumerate(dense_rows):
        entry = get_or_create_entry(d_row.chunk_id, d_row)
        entry["dense_score"] = float(d_row.similarity)
        # RRF formula: 1 / (K + rank)
        rank = idx + 1
        entry["rrf_score"] += 1.0 / (RRF_K + rank)

    # Process Sparse Leg
    for idx, s_row in enumerate(sparse_rows):
        entry = get_or_create_entry(s_row["chunk_id"], s_row)
        entry["bm25_score"] = float(s_row["score"])
        rank = idx + 1
        entry["rrf_score"] += 1.0 / (RRF_K + rank)

    # Convert map to list and sort by rrf_score descending
    fused_results = list(fused_map.values())
    fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)

    # Round fused scores for output cleanliness
    for item in fused_results:
        item["rrf_score"] = round(item["rrf_score"], 6)

    top_results = fused_results[:top_k]
    logger.info(
        "RRF Hybrid search fused %d candidates down to %d (top %d returned) for query: %.60r",
        len(fused_results),
        len(top_results),
        top_k,
        question,
    )
    return top_results
