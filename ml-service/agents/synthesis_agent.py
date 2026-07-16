"""
FinLens ml-service — agents/synthesis_agent.py

Synthesis Agent: synthesises the final answer from retrieval and Table Agent
results, enforcing citations via Pydantic validation.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agents.schemas import AgentState, Citation, SynthesisOutput
from llm.interface import build_llm_provider, ExtractiveProvider

logger = logging.getLogger(__name__)


def run_synthesis(state: AgentState) -> dict[str, Any]:
    """LangGraph node function for the Synthesis Agent.

    Args:
        state: Shared LangGraph state.

    Returns:
        Partial AgentState updates: {"final_answer": ..., "citations": ...}
    """
    question = state.get("question", "")
    query_type = state.get("query_type", "factual")
    retrieved_chunks = state.get("retrieved_chunks", [])
    table_result = state.get("table_result")

    # ── 1. Refusal Path Check ─────────────────────────────────────────────────
    is_refusal = False

    # Numeric queries refusal
    if query_type == "numeric" and table_result == "insufficient grounded information":
        is_refusal = True

    # Empty retrieval context refusal
    if not retrieved_chunks and not table_result:
        is_refusal = True

    if is_refusal:
        refusal_msg = "Insufficient grounded information: no relevant passages or tables were found to answer the question."
        output = SynthesisOutput(answer=refusal_msg, citations=[])
        return {
            "final_answer": output.answer,
            "citations": output.citations,
        }

    # ── 2. Numeric / Table Query Path ─────────────────────────────────────────
    if query_type == "numeric" and table_result:
        # TableAgent placed the selected table chunk at retrieved_chunks[0]
        ref_chunk = retrieved_chunks[0]
        table_caption = ref_chunk.raw_text or "financial table"
        
        # Build answer
        llm_provider = build_llm_provider()
        if isinstance(llm_provider, ExtractiveProvider):
            answer = f"Based on the structured table in [Source 1] ({table_caption}): the value is {table_result}."
        else:
            prompt = (
                "You are a financial analyst assistant. The structured table QA agent found that "
                f"the answer is '{table_result}' based on the table '{table_caption}'.\n\n"
                "Formulate a concise, clear sentence reporting this result and citing [Source 1] inline.\n"
                "--- Answer (cite [Source 1] inline) ---"
            )
            try:
                answer = llm_provider.complete(prompt)
                # Ensure it has the citation text
                if "[Source 1]" not in answer and "[1]" not in answer:
                    answer += " [Source 1]"
            except Exception as exc:
                logger.warning("SynthesisAgent: LLM completion failed for table result: %s", exc)
                answer = f"Based on the structured table in [Source 1] ({table_caption}): the value is {table_result}."

        citations = [
            Citation(
                chunk_id=ref_chunk.chunk_id,
                filing_id=ref_chunk.filing_id,
                page_no=ref_chunk.page_no,
            )
        ]
        
        output = SynthesisOutput(answer=answer, citations=citations)
        return {
            "final_answer": output.answer,
            "citations": output.citations,
        }

    # ── 3. Factual / Comparison / Trend Query Path ────────────────────────────
    llm_provider = build_llm_provider()

    if isinstance(llm_provider, ExtractiveProvider):
        # Convert RetrievedChunk objects to dicts matching the extractive signature
        chunk_dicts = [
            {
                "chunk_id": c.chunk_id,
                "filing_id": c.filing_id,
                "company": c.company,
                "page_no": c.page_no,
                "raw_text": c.raw_text,
            }
            for c in retrieved_chunks
        ]
        answer = llm_provider.build_answer(question, chunk_dicts)
        citations = [
            Citation(chunk_id=c.chunk_id, filing_id=c.filing_id, page_no=c.page_no)
            for c in retrieved_chunks
        ]
    else:
        # Construct the context prompt
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            context_parts.append(
                f"[Source {idx}] {chunk.company} · {chunk.filing_id} · Page {chunk.page_no}:\n{chunk.raw_text}"
            )
        context_block = "\n\n".join(context_parts)
        prompt = (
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
        try:
            answer = llm_provider.complete(prompt)
        except Exception as exc:
            logger.error("SynthesisAgent: LLM completion failed: %s", exc)
            raise

        # Parse inline sources [Source N] or [N]
        ref_indices = set()
        for m in re.finditer(r"\[(?:Source\s+)?(\d+)\]", answer):
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(retrieved_chunks):
                ref_indices.add(idx)

        if ref_indices:
            citations = [
                Citation(
                    chunk_id=retrieved_chunks[i].chunk_id,
                    filing_id=retrieved_chunks[i].filing_id,
                    page_no=retrieved_chunks[i].page_no,
                )
                for i in sorted(list(ref_indices))
            ]
        else:
            # Fallback to citing all retrieved chunks if LLM missed inline markers
            citations = [
                Citation(chunk_id=c.chunk_id, filing_id=c.filing_id, page_no=c.page_no)
                for c in retrieved_chunks
            ]

    # Validate output schema
    output = SynthesisOutput(answer=answer, citations=citations)

    return {
        "final_answer": output.answer,
        "citations": output.citations,
    }
