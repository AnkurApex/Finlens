"""
FinLens ml-service — agents/schemas.py

Pydantic v2 schemas and LangGraph TypedDict state for the multi-agent pipeline.

Phase 3A adds:
  - QueryType   — the 4-way classification literal
  - RouterInput  — thin wrapper so the classifier has a typed contract
  - RouterOutput — structured output from the Router Agent (never an answer)
  - AgentState   — LangGraph TypedDict shared across all graph nodes

Design decisions:
  - RouterOutput.reasoning is a human-readable string logged for debugging and
    Langfuse traces (Phase 5). It must never be surfaced to end users as an
    answer — Rules §4 / Architecture.md §4.
  - AgentState uses total=False on optional fields so LangGraph node functions
    can return partial dicts without KeyError on unset keys.
  - query_type in AgentState is separate from the Phase 2 api/schemas.py
    QueryResponse.query_type to avoid coupling the agent internals to the HTTP
    response format. The /query endpoint translates between them.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator

# ── Query type ────────────────────────────────────────────────────────────────

QueryType = Literal["factual", "comparison", "trend", "numeric"]

_QUERY_TYPE_DESCRIPTIONS: dict[str, str] = {
    "factual": "A single-entity factual lookup (risk factors, litigation, strategy, …).",
    "comparison": "A cross-entity comparison requiring separate retrievals per entity.",
    "trend": "A time-series or directional trend question (YoY, quarterly, multi-year).",
    "numeric": "A numeric/financial data question — must route through Table Agent (Phase 3B).",
}


# ── Router Agent I/O ──────────────────────────────────────────────────────────


class RouterInput(BaseModel):
    """Input to the Router Agent.

    Intentionally thin — the Router only needs the raw question.
    Filters (company, filing_id) are carried in AgentState and applied
    downstream by the Retrieval Agent.
    """

    question: str = Field(
        ...,
        min_length=3,
        max_length=1024,
        description="Natural-language question to classify.",
        examples=["What are Apple's main risk factors?"],
    )


class RouterOutput(BaseModel):
    """Structured output from the Router Agent.

    Rules: the Router Agent must NEVER produce an answer or summarise the
    filing content. Its only job is classification metadata.

    Fields:
        query_type:       One of the 4 canonical query types.
        confidence:       Float 0–1; 1.0 for deterministic keyword matches,
                          lower for ambiguous inputs.
        reasoning:        Human-readable debug string for Langfuse traces.
                          Never exposed to end users.
        keywords_matched: Subset of the question tokens that triggered
                          this classification.
    """

    query_type: QueryType = Field(
        description="Classified query type — drives conditional routing in the graph.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Classification confidence (1.0 = deterministic keyword match).",
    )
    reasoning: str = Field(
        description=(
            "Debug reasoning string for observability. "
            "Must NOT be used as an answer to the user's question."
        ),
    )
    keywords_matched: list[str] = Field(
        default_factory=list,
        description="Tokens in the question that triggered this classification.",
    )


# ── Retrieval Agent I/O ───────────────────────────────────────────────────────


class RetrievalInput(BaseModel):
    """Input to the Retrieval Agent.

    Enforces types and bounds on parameters before entering search functions.
    """

    question: str = Field(
        ...,
        min_length=3,
        max_length=1024,
        description="Question to run retrieval for.",
    )
    company: str | None = Field(
        default=None,
        description="Optional company filter.",
    )
    filing_id: str | None = Field(
        default=None,
        description="Optional filing_id filter.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to return.",
    )
    min_similarity: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity threshold (for dense candidates).",
    )
    search_mode: Literal["dense", "sparse", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval engine to use (dense vector, sparse BM25, or hybrid RRF).",
    )


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with its metadata and various retrieval scores."""

    chunk_id: str = Field(..., description="Stable UUID of the chunk.")
    filing_id: str = Field(..., description="Filing identifier.")
    company: str = Field(..., description="Company name.")
    page_no: int = Field(..., description="Page number.")
    is_table: bool = Field(..., description="Whether the chunk is a table.")
    raw_text: str = Field(..., description="Prose body or table caption text.")
    table_json: dict | None = Field(default=None, description="Structured table JSON data.")
    dense_score: float | None = Field(default=None, description="Dense cosine similarity score.")
    bm25_score: float | None = Field(default=None, description="BM25 sparse score.")
    rrf_score: float | None = Field(default=None, description="RRF fused score.")


class RetrievalOutput(BaseModel):
    """Structured output from the Retrieval Agent."""

    retrieved_chunks: list[RetrievedChunk] = Field(
        description="List of retrieved chunks with metadata and scores.",
    )
    search_mode: Literal["dense", "sparse", "hybrid"] = Field(
        description="Search mode used for the retrieval.",
    )
    reason: str | None = Field(
        default=None,
        description="Optional debugging/reasoning text (e.g. details of multi-entity routing).",
    )


# ── Synthesis Agent I/O (defined here so AgentState can reference Citation) ──


class Citation(BaseModel):
    """Source citation for a synthesized fact."""

    chunk_id: str = Field(..., description="UUID of the cited chunk.")
    filing_id: str = Field(..., description="Source filing ID.")
    page_no: int = Field(..., description="1-indexed page number in source filing.")


class SynthesisOutput(BaseModel):
    """Structured output from the Synthesis Agent.

    Enforces that non-refusal answers must contain at least one citation.
    """

    answer: str = Field(..., description="Coherent, synthesized answer.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Source citations mapping to the answer contents.",
    )

    @model_validator(mode="after")
    def validate_citations_present(self) -> "SynthesisOutput":
        is_refusal = "insufficient grounded information" in self.answer.lower()
        if not is_refusal and len(self.citations) < 1:
            raise ValueError(
                "Every synthesized answer must contain at least one source citation "
                "(chunk_id + page_no). Empty citations lists are only allowed "
                "for 'insufficient grounded information' refusal responses."
            )
        return self


# ── LangGraph agent state ─────────────────────────────────────────────────────


class AgentState(TypedDict, total=False):
    """Shared state dict passed between LangGraph nodes.

    All fields are optional (total=False) so individual node functions can
    return partial updates — the standard LangGraph pattern.

    Populated progressively through the graph:
      Router node  → query_type, router_output
      Retrieval node (Phase 3B) → retrieved_chunks, search_mode
      Table node    (Phase 3B) → table_result
      Synthesis node (Phase 3B) → final_answer, citations

    Required fields (always present after the Router node):
      question    — the original user question (set by the graph invoker)
      query_type  — set by Router node
    """

    # ── Inputs (set by caller before graph.invoke) ────────────────────────────
    question: str
    company: str | None
    filing_id: str | None
    top_k: int
    min_similarity: float
    search_mode: Literal["dense", "sparse", "hybrid"]

    # ── Router node output ────────────────────────────────────────────────────
    query_type: QueryType
    router_output: RouterOutput

    # ── Retrieval node output (Phase 3B) ─────────────────────────────────────
    retrieved_chunks: list[RetrievedChunk]

    # ── Table node output (Phase 3B) ──────────────────────────────────────────
    table_result: str | None

    # ── Synthesis node output (Phase 3B) ──────────────────────────────────────
    final_answer: str | None
    citations: list[Citation]

    # ── Error propagation ─────────────────────────────────────────────────────
    error: str | None


