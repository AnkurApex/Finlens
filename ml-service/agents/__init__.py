"""
FinLens agents package.

Phase 3A public API:
  classify_query    — standalone classifier (no LangGraph required)
  RouterOutput      — Pydantic v2 output schema from the Router Agent
  AgentState        — LangGraph TypedDict shared across all graph nodes
  build_router_graph — compile the Phase 3A StateGraph
"""

from agents.router_agent import classify_query, build_router_graph
from agents.retrieval_agent import run_retrieval, retrieve_hybrid
from agents.table_agent import run_table_agent
from agents.synthesis_agent import run_synthesis
from agents.schemas import (
    AgentState,
    QueryType,
    RouterInput,
    RouterOutput,
    RetrievalInput,
    RetrievalOutput,
    Citation,
    SynthesisOutput,
)

__all__ = [
    "classify_query",
    "build_router_graph",
    "run_retrieval",
    "retrieve_hybrid",
    "run_table_agent",
    "run_synthesis",
    "AgentState",
    "QueryType",
    "RouterInput",
    "RouterOutput",
    "RetrievalInput",
    "RetrievalOutput",
    "Citation",
    "SynthesisOutput",
]
