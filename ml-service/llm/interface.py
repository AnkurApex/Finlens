"""
FinLens ml-service — llm/interface.py

LLM provider interface and concrete implementations for Phase 2.

Design decisions:
  - Protocol-based structural typing keeps the interface swappable without
    inheritance — same pattern used in retrieval/embeddings.py.
  - build_llm_provider() is the single factory callers import.  It reads
    OPENAI_API_KEY from the environment and returns either an OpenAIProvider
    or an ExtractiveProvider (no-key fallback).  The /query router never needs
    to know which concrete class it holds.
  - ExtractiveProvider is *not* a workaround — it is a deliberate grounded
    fallback that returns cited text from retrieved chunks.  This is preferable
    to hallucinating an answer when no API key is present.
  - Numeric questions are handled upstream in the router (api/query.py); the
    LLM providers here just do text completion.
"""

from __future__ import annotations

import logging
import os
import textwrap
from typing import Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ── Protocol ──────────────────────────────────────────────────────────────────


@runtime_checkable
class LLMProvider(Protocol):
    """Structural interface for LLM completion providers.

    Any class implementing complete() satisfies this protocol.
    """

    @property
    def model_name(self) -> str:
        """Human-readable model identifier logged in QueryResponse.model_used."""
        ...

    def complete(self, prompt: str) -> str:
        """Return a completion for the given prompt string."""
        ...


# ── OpenAI provider ───────────────────────────────────────────────────────────


class OpenAIProvider:
    """OpenAI chat-completion provider (gpt-4o-mini by default).

    Reads OPENAI_API_KEY and OPENAI_MODEL from environment.
    Raises ImportError if the openai package is not installed.
    Raises ValueError if OPENAI_API_KEY is not set (callers should use
    build_llm_provider() which falls back gracefully).
    """

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            import openai  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "openai package not installed. Run: pip install openai>=1.30"
            ) from exc

        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is not set")

        self._model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._client = openai.OpenAI(api_key=resolved_key)


    @property
    def model_name(self) -> str:
        return self._model

    def complete(self, prompt: str) -> str:
        """Call the OpenAI Chat Completions API and return the assistant reply."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,  # low temperature → more faithful to retrieved context
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""


# ── Extractive fallback provider ──────────────────────────────────────────────


class ExtractiveProvider:
    """No-LLM fallback that builds an answer from retrieved chunk excerpts.

    Used when OPENAI_API_KEY is absent.  Returns grounded text only — no
    generation, no hallucination risk.  Marked clearly in model_used field.

    The answer is a structured concatenation:
      - A header explaining this is an extractive answer
      - Each chunk's excerpt with its filing and page reference
    """

    _MODEL_NAME = "extractive-fallback"

    @property
    def model_name(self) -> str:
        return self._MODEL_NAME

    def complete(self, prompt: str) -> str:  # noqa: ARG002
        """Not used directly — ExtractiveProvider.build_answer() is called instead.

        This satisfies the Protocol interface so the provider can be passed
        generically, but the router calls build_answer() with structured chunk
        data to produce a better extractive response than a plain prompt would.
        """
        return (
            "[Extractive fallback] Configure OPENAI_API_KEY for LLM synthesis. "
            "See build_answer() for the structured extractive path."
        )

    def build_answer(self, question: str, chunks: list[dict]) -> str:
        """Build a grounded extractive answer from retrieved chunk dicts.

        Args:
            question: The original user question (used in the header).
            chunks: List of dicts with keys: filing_id, page_no, company, raw_text.

        Returns:
            Multi-line string combining question context + excerpt-cited passages.
        """
        if not chunks:
            return "No relevant passages found above the similarity threshold."

        lines: list[str] = [
            f"Question: {question}",
            "",
            "The following passages were retrieved from ingested filings "
            "(extractive — no LLM synthesis; configure OPENAI_API_KEY to enable):",
            "",
        ]

        for i, chunk in enumerate(chunks, start=1):
            excerpt = textwrap.shorten(chunk.get("raw_text", ""), width=400, placeholder="…")
            lines.append(
                f"[{i}] {chunk.get('company', 'Unknown')} · "
                f"{chunk.get('filing_id', '')} · p.{chunk.get('page_no', '?')}:"
            )
            lines.append(f"    {excerpt}")
            lines.append("")

        return "\n".join(lines).rstrip()


# ── Factory ───────────────────────────────────────────────────────────────────


def build_llm_provider() -> LLMProvider:
    """Return the best available LLM provider.

    Resolution order:
      1. ExtractiveProvider — returned immediately if OPENAI_API_KEY is blank
         or not set.  This is the *default* verification path; no OpenAI
         import or client is initialised.
      2. OpenAIProvider — only attempted when the key is non-empty.  Falls
         back to ExtractiveProvider if the openai package is missing or
         the key is rejected at instantiation.

    This function is called once at startup in main.py and the result is
    stored as an app-level dependency.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if not api_key:
        # Fast path: no key → no OpenAI import, no client, no exception.
        logger.warning(
            "OPENAI_API_KEY is not set. Using ExtractiveProvider (grounded "
            "excerpts — no LLM call). Set OPENAI_API_KEY in .env to enable "
            "LLM synthesis."
        )
        return ExtractiveProvider()

    try:
        provider = OpenAIProvider(api_key=api_key)
        logger.info("LLM provider: OpenAI (%s)", provider.model_name)
        return provider
    except (ValueError, ImportError) as exc:
        logger.warning(
            "OpenAI provider unavailable (%s). Falling back to extractive answers.",
            exc,
        )
        return ExtractiveProvider()

