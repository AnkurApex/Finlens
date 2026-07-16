"""
FinLens ml-service — api/schemas.py

Pydantic v2 request/response models for the /query endpoint (Phase 2).

Design decisions:
  - QueryResponse.citations is mandatory (never empty on a successful answer).
    A response without citations is a bug — Rules §3.
  - query_type distinguishes factual / numeric_warning / insufficient so
    callers (and future Spring Boot gateway) can handle each case explicitly.
  - Citation includes excerpt (first 200 chars of raw_text) so the caller can
    render a hover-tooltip without a second round-trip.
  - min_similarity has a sensible default but is overridable per-request so
    integration tests can lower it during development.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ── Request ───────────────────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    """Incoming question to the /query endpoint."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1024,
        description="Natural-language question about an ingested filing.",
        examples=["What are Apple's main risk factors?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve from pgvector.",
    )
    company: str | None = Field(
        default=None,
        description=(
            "Optional company name filter (exact match on the `company` column). "
            "Leave blank to search across all ingested filings."
        ),
        examples=["Apple Inc."],
    )
    filing_id: str | None = Field(
        default=None,
        description=(
            "Optional filing identifier filter (exact match on the `filing_id` column). "
            "Use to restrict retrieval to a single filing, e.g. 'AAPL_10K_2025'."
        ),
        examples=["AAPL_10K_2025"],
    )
    min_similarity: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum cosine similarity threshold. Chunks below this score are "
            "discarded. Lower values recall more context at the risk of noise."
        ),
    )


# ── Citation ──────────────────────────────────────────────────────────────────


class Citation(BaseModel):
    """Source provenance for a single retrieved chunk.

    Rules §3: every synthesised answer must cite chunk_id + page_no.
    This model enforces that at the schema level.
    """

    chunk_id: str = Field(description="UUID primary key of the source chunk.")
    filing_id: str = Field(
        description="Identifier of the filing (e.g. 'AAPL_10K_2025')."
    )
    company: str = Field(description="Company name from the filing metadata.")
    page_no: int = Field(description="1-indexed page number within the filing.")
    section_type: str | None = Field(
        default=None,
        description="Section tag (e.g. 'risk_factors') if available.",
    )
    similarity: float = Field(
        description="Cosine similarity score between query and this chunk."
    )
    excerpt: str = Field(
        description="First ~200 characters of the chunk text for inline reference."
    )


# ── Response ──────────────────────────────────────────────────────────────────


class QueryResponse(BaseModel):
    """Full response from the /query endpoint.

    query_type semantics:
      - "factual"          — normal grounded answer with LLM synthesis or extractive fallback
      - "numeric_warning"  — question appears numeric; Table Agent not yet active (Phase 3)
      - "insufficient"     — retrieval found no chunks above the similarity threshold
    """

    answer: str = Field(description="Synthesised or extractive answer text.")
    citations: list[Citation] = Field(
        description=(
            "Ordered list of source chunks used in the answer (Rules §3: never empty "
            "on a successful factual response)."
        )
    )
    query_type: Literal["factual", "numeric_warning", "insufficient"] = Field(
        description="Classification of how this response was generated."
    )
    model_used: str = Field(
        description=(
            "LLM model name if synthesis was used, or 'extractive-fallback' "
            "if no LLM API key is configured."
        )
    )
    retrieval_count: int = Field(
        description="Number of chunks retrieved above the similarity threshold."
    )
    warning: str | None = Field(
        default=None,
        description="Optional advisory message (e.g. numeric QA limitation).",
    )


# ── Error ─────────────────────────────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """Structured error response for all 4xx/5xx paths.

    Rules §4: endpoints must never return raw stack traces.
    """

    status: str = Field(description="Short error category (e.g. 'retrieval_error').")
    reason: str = Field(description="Human-readable description of the failure.")
