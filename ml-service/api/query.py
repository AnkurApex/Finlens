"""
FinLens ml-service — api/query.py

POST /query endpoint — Phase 2 single-agent RAG prototype.

Pipeline:
  1. Validate QueryRequest (Pydantic)
  2. Detect numeric query keywords → return numeric_warning with extractive context
  3. Embed question → pgvector top-k retrieval (cosine similarity)
  4. Guard: if no chunks above threshold → return "insufficient" response
  5. Build LLM prompt (system role + context + question)
  6. Call llm_provider.complete() → answer string
  7. Assemble QueryResponse with mandatory citations

Rules enforced:
  - §3: every response includes citations (page_no, filing_id, chunk_id)
  - §3: numeric queries get a warning; Table Agent is Phase 3
  - §4: "insufficient grounded information" path when retrieval is empty
  - §4: structured error responses (never raw stack traces)
"""

from __future__ import annotations

import logging
import textwrap
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from api.schemas import Citation, ErrorResponse, QueryRequest, QueryResponse
from retrieval.pgvector_search import ChunkRow, retrieve_chunks

if TYPE_CHECKING:
    from llm.interface import LLMProvider, ExtractiveProvider

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])

# ── Numeric keyword detection ─────────────────────────────────────────────────

# These keywords suggest the user is asking for a specific number or table value.
# The Table Agent (Phase 3) handles these properly.  For now we retrieve context
# and attach a clear warning rather than silently generating a number.
_NUMERIC_KEYWORDS: frozenset[str] = frozenset(
    {
        "how much", "total", "revenue", "net income", "earnings", "ebitda",
        "profit", "loss", "debt", "liabilities", "assets", "cash", "capex",
        "capital expenditure", "eps", "per share", "margin", "ratio",
        "balance sheet", "income statement", "cash flow", "dividend",
        "shares outstanding", "market cap", "p/e", "price to earnings",
        "interest rate", "yield", "basis points", "bps",
        "how many", "what is the", "what was the", "calculate",
        "quarterly", "annual", "fiscal year", "fy2", "q1", "q2", "q3", "q4",
    }
)

_NUMERIC_WARNING = (
    "⚠️  Numeric / table QA is not fully enabled in Phase 2. "
    "The Table Agent (Phase 3) will answer numeric questions from structured "
    "table data to prevent hallucinated figures. "
    "The passages below are retrieved context — verify any numbers against the "
    "source filing before use."
)


def _is_numeric_question(question: str) -> bool:
    """Return True if the question appears to be asking for a numeric value."""
    q_lower = question.lower()
    return any(kw in q_lower for kw in _NUMERIC_KEYWORDS)


# ── Prompt builder ────────────────────────────────────────────────────────────


def _build_prompt(question: str, chunks: list[ChunkRow]) -> str:
    """Build the LLM prompt from retrieved chunks.

    Each chunk is labelled with its filing, page number, and similarity score
    so the LLM can ground its answer and cite sources.
    """
    context_parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        excerpt = textwrap.shorten(chunk.raw_text, width=500, placeholder="…")
        context_parts.append(
            f"[Source {i}] {chunk.company} · {chunk.filing_id} · Page {chunk.page_no} "
            f"(similarity={chunk.similarity:.4f}):\n{excerpt}"
        )

    context_block = "\n\n".join(context_parts)

    return (
        "You are a financial analyst assistant. Your job is to answer questions "
        "about SEC filings accurately and concisely, citing only the provided "
        "source passages. Do NOT fabricate information. If the passages do not "
        "contain enough information to answer definitively, say so explicitly.\n\n"
        "Use the following retrieved passages to answer the question. "
        "Reference sources as [Source N] inline.\n\n"
        f"--- Retrieved Passages ---\n{context_block}\n\n"
        f"--- Question ---\n{question}\n\n"
        "--- Answer (cite sources inline, e.g. [Source 1]) ---"
    )


# ── Citation builder ──────────────────────────────────────────────────────────


def _build_citations(chunks: list[ChunkRow]) -> list[Citation]:
    return [
        Citation(
            chunk_id=chunk.chunk_id,
            filing_id=chunk.filing_id,
            company=chunk.company,
            page_no=chunk.page_no,
            section_type=chunk.section_type,
            similarity=chunk.similarity,
            excerpt=textwrap.shorten(chunk.raw_text, width=200, placeholder="…"),
        )
        for chunk in chunks
    ]


# ── Dependency: get LLM provider from app state ───────────────────────────────


def _get_llm_provider(request: Request) -> "LLMProvider":
    return request.app.state.llm_provider


# ── Endpoint ──────────────────────────────────────────────────────────────────


@router.post(
    "",
    response_model=QueryResponse,
    responses={
        200: {"model": QueryResponse},
        422: {"description": "Validation error"},
        500: {"model": ErrorResponse},
    },
    summary="Ask a question about ingested SEC filings",
    description=(
        "Embeds the question, retrieves the top-k most similar chunks from pgvector, "
        "synthesises an answer with an LLM (or returns an extractive fallback if no "
        "API key is configured), and returns a mandatory citation list."
    ),
)
async def query_endpoint(
    body: QueryRequest,
    llm_provider: "LLMProvider" = Depends(_get_llm_provider),
) -> JSONResponse:
    """Phase 2 single-agent RAG query handler."""

    # ── 1. Detect numeric questions ──────────────────────────────────────────
    is_numeric = _is_numeric_question(body.question)

    # ── 2. Retrieve chunks ───────────────────────────────────────────────────
    try:
        chunks = retrieve_chunks(
            question=body.question,
            top_k=body.top_k,
            company_filter=body.company,
            filing_id_filter=body.filing_id,
            min_similarity=body.min_similarity,
            prose_only=False,  # Phase 3 will route numeric → table chunks only
        )
    except Exception as exc:
        logger.exception("Retrieval failed for question: %.60r", body.question)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="retrieval_error",
                reason=f"pgvector retrieval failed: {exc}",
            ).model_dump(),
        )

    # ── 3. Guard: insufficient context ────────────────────────────────────────
    if not chunks:
        logger.warning(
            "No chunks above min_similarity=%.2f for query: %.60r",
            body.min_similarity,
            body.question,
        )
        return JSONResponse(
            content=QueryResponse(
                answer=(
                    "Insufficient grounded information: no passages above the "
                    f"similarity threshold ({body.min_similarity}) were found "
                    "in the ingested filings. Try rephrasing or lowering min_similarity."
                ),
                citations=[],
                query_type="insufficient",
                model_used="none",
                retrieval_count=0,
                warning=None,
            ).model_dump()
        )

    # ── 4. Build citations (always, regardless of numeric status) ─────────────
    citations = _build_citations(chunks)

    # ── 5a. Numeric question path ─────────────────────────────────────────────
    if is_numeric:
        # Build extractive context without calling the LLM.
        # Accurate numeric answers require the Table Agent (Phase 3).
        from llm.interface import ExtractiveProvider  # noqa: PLC0415

        extractor = ExtractiveProvider()
        chunk_dicts = [
            {
                "filing_id": c.filing_id,
                "company": c.company,
                "page_no": c.page_no,
                "raw_text": c.raw_text,
            }
            for c in chunks
        ]
        extractive_answer = extractor.build_answer(body.question, chunk_dicts)

        return JSONResponse(
            content=QueryResponse(
                answer=extractive_answer,
                citations=citations,
                query_type="numeric_warning",
                model_used="extractive-fallback",
                retrieval_count=len(chunks),
                warning=_NUMERIC_WARNING,
            ).model_dump()
        )

    # ── 5b. Factual question path ─────────────────────────────────────────────
    prompt = _build_prompt(body.question, chunks)

    try:
        from llm.interface import ExtractiveProvider  # noqa: PLC0415

        if isinstance(llm_provider, ExtractiveProvider):
            # Extractive fallback: don't use the generic prompt; use build_answer()
            chunk_dicts = [
                {
                    "filing_id": c.filing_id,
                    "company": c.company,
                    "page_no": c.page_no,
                    "raw_text": c.raw_text,
                }
                for c in chunks
            ]
            answer = llm_provider.build_answer(body.question, chunk_dicts)
        else:
            answer = llm_provider.complete(prompt)
    except Exception as exc:
        logger.exception("LLM completion failed")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="llm_error",
                reason=f"LLM completion failed: {exc}",
            ).model_dump(),
        )

    return JSONResponse(
        content=QueryResponse(
            answer=answer,
            citations=citations,
            query_type="factual",
            model_used=llm_provider.model_name,
            retrieval_count=len(chunks),
            warning=None,
        ).model_dump()
    )
