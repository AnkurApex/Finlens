"""
FinLens ml-service — FastAPI application entry point.

Phase 1: health check only.
Phase 2: /query endpoint — single-agent RAG prototype (embed → retrieve → LLM → cite).
Phase 3+: agent routes registered here.
"""

import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from api.query import router as query_router
from llm.interface import build_llm_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FinLens ML Service",
    description=(
        "Multi-agent financial filing QA system. "
        "Phase 2: single-agent RAG prototype — embed → pgvector retrieval → LLM → cited answer. "
        "Phase 3+: hybrid retrieval (pgvector dense + BM25 sparse), Router Agent, Table Agent."
    ),
    version="0.2.0",
)


# ── Startup ───────────────────────────────────────────────────────────────────


@app.on_event("startup")
async def startup() -> None:
    """Initialise shared state on startup.

    LLM provider is built once here and stored on app.state so the /query
    endpoint can retrieve it via FastAPI's Depends() without re-constructing
    it on every request.
    """
    provider = build_llm_provider()
    app.state.llm_provider = provider
    logger.info(
        "FinLens ML Service started — Phase 2. LLM provider: %s",
        provider.model_name,
    )


# ── Health check ─────────────────────────────────────────────────────────────


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Liveness probe — confirms the service is reachable."""
    llm_mode = getattr(
        getattr(app.state, "llm_provider", None), "model_name", "initialising"
    )
    return {"status": "ok", "phase": "2", "llm_mode": llm_mode}


# ── Phase 2: single-agent RAG endpoint ───────────────────────────────────────

app.include_router(query_router, prefix="/query")

# ── Phase 3: multi-agent routes (not yet implemented) ────────────────────────
# from api.agents import router as agent_router
# app.include_router(agent_router, prefix="/agents")
