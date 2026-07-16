"""
FinLens ml-service — agents/router_agent.py

Router Agent: classifies an incoming query as factual / comparison / trend /
numeric and sets the conditional-edge routing key in AgentState.

Phase 3A scope:
  - Deterministic keyword + regex classifier (no LLM call — zero API cost).
  - LangGraph StateGraph with Router node + stub downstream nodes.
  - Downstream stubs (retrieval, table, synthesis) return immediately; the
    Phase 2 /query HTTP endpoint remains the active answer path.

Architecture contract (Rules §4 / Architecture.md §4):
  - The Router Agent must NEVER produce an answer or generate prose.
  - It returns ONLY classification metadata in RouterOutput.
  - Stub nodes also return no answer prose.

Design decisions:
  - Keyword priority order: numeric > comparison > trend > factual.
    Numeric is highest priority because a question like "How did Apple's
    revenue trend?" contains both trend and numeric keywords — the numeric
    routing is safer (Table Agent, not free-text generation).
  - Confidence = 1.0 for deterministic keyword hits; 0.6 for default fallback.
    This gives downstream observability tooling (Langfuse, Phase 5) a signal
    to flag uncertain classifications for human review.
  - build_router_graph() returns a compiled LangGraph StateGraph. It is safe
    to call multiple times — each call produces a fresh graph instance.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agents.schemas import AgentState, QueryType, RouterOutput

logger = logging.getLogger(__name__)


# ── Keyword / pattern tables ──────────────────────────────────────────────────

# Strong trend framing: evaluated BEFORE numeric keywords.
# These patterns signal an explicit time-series intent that overrides a
# generic metric keyword match. Rationale: "How did revenue trend over 3 years?"
# is a trend question even though 'revenue' is a numeric keyword — the user
# wants directional/temporal insight, not a single point-in-time value.
# If a question has ONLY metric keywords (no time-series framing), it stays
# as numeric and routes to the Table Agent.
_STRONG_TREND_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\btrend(s|ing)?\b", re.I),
    re.compile(r"\bover\s+the\s+(last|past)\s+\d+\s+years?\b", re.I),
    re.compile(r"\byear[- ]over[- ]year\b|\byoy\b", re.I),
    re.compile(r"\bquarter[- ]over[- ]quarter\b|\bqoq\b", re.I),
    re.compile(r"\bhistor(y|ical|ically)\b", re.I),
    re.compile(r"\bover\s+time\b", re.I),
    re.compile(r"\bmulti[- ]year\b", re.I),
    re.compile(r"\b(last|past)\s+\d+\s+(quarter|year|fiscal)\b", re.I),
]

# Numeric: explicit financial metric keywords and patterns.
# Evaluated AFTER strong trend framing (see classify_query priority comment).
# Rules §3: any numeric/financial metric question without trend framing must
# route to the Table Agent — never free-text generation.
_NUMERIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(revenue|revenues)\b", re.I),
    re.compile(r"\b(total\s+)?debt\b", re.I),
    re.compile(r"\b(net\s+)?(income|loss|profit|earnings)\b", re.I),
    re.compile(r"\bebitda\b", re.I),
    re.compile(r"\b(gross|operating|net)\s+margin\b", re.I),
    re.compile(r"\b(eps|earnings\s+per\s+share)\b", re.I),
    re.compile(r"\b(cash\s+(flow|position|equivalents))\b", re.I),
    re.compile(r"\b(capex|capital\s+expenditure)\b", re.I),
    re.compile(r"\b(dividend|buyback|repurchase)\b", re.I),
    re.compile(r"\b(assets?|liabilities?|equity)\b", re.I),
    re.compile(r"\b(expense|expenses|cost|costs)\b", re.I),
    re.compile(r"\b(salary|salaries|compensation|pay)\b", re.I),
    re.compile(r"\bhow\s+much\b", re.I),
    re.compile(r"\bwhat\s+(was|were|is|are)\s+.*(amount|figure|number|value)\b", re.I),
    # currency/percentage patterns
    re.compile(r"\$\s*\d", re.I),
    re.compile(r"\d+(\.\d+)?\s*%", re.I),
    re.compile(r"\b\d+(\.\d+)?\s*(billion|million|trillion|bn|mn)\b", re.I),
]

# Comparison: cross-entity comparison keywords.
# Note: requires explicit comparative framing — "Apple vs Microsoft" alone
# is not enough without a question context, but the keyword match is sufficient
# for Phase 3A classification.
_COMPARISON_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bcompar(e|ing|ison)\b", re.I),
    re.compile(r"\bversus\b|\bvs\.?\b", re.I),
    re.compile(r"\bdifference\s+between\b", re.I),
    re.compile(r"\bcontrast\b", re.I),
    re.compile(r"\brelative\s+to\b", re.I),
    re.compile(r"\bside[- ]by[- ]side\b", re.I),
    re.compile(r"\bboth\s+compan(y|ies)\b", re.I),
]

# Trend: time-series and directional keywords.
_TREND_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\btrend(s|ing)?\b", re.I),
    re.compile(r"\bover\s+the\s+(last|past)\s+\d+\s+years?\b", re.I),
    re.compile(r"\byear[- ]over[- ]year\b|\byoy\b", re.I),
    re.compile(r"\bquarter[- ]over[- ]quarter\b|\bqoq\b", re.I),
    re.compile(r"\b(grew|grown|grow|growth)\b", re.I),
    re.compile(r"\b(declined|decline|declining|decreased|decrease)\b", re.I),
    re.compile(r"\b(increased|increase|increasing)\b", re.I),
    re.compile(r"\bhistor(y|ical|ically)\b", re.I),
    re.compile(r"\bover\s+time\b", re.I),
    re.compile(r"\bmulti[- ]year\b", re.I),
    re.compile(r"\b(last|past)\s+\d+\s+(quarter|year|fiscal)\b", re.I),
]


def _match_patterns(
    text: str, patterns: list[re.Pattern[str]]
) -> list[str]:
    """Return all unique matched strings from text for the given pattern list."""
    matched: list[str] = []
    for pat in patterns:
        m = pat.search(text)
        if m:
            matched.append(m.group(0).strip().lower())
    return matched


# ── Core classifier ───────────────────────────────────────────────────────────


def classify_query(question: str) -> RouterOutput:
    """Classify a natural-language question into one of 4 QueryTypes.

    Evaluation order:
      1. Strong trend framing (explicit time-series keywords like 'trend',
         'over the last N years', 'yoy') — checked first so that questions
         like "How did Apple revenue trend over the last 3 years?" are
         correctly classified as trend even though 'revenue' is a numeric
         keyword.
      2. Numeric — financial metric keywords without explicit trend framing.
         Rules §3: always routes to Table Agent.
      3. Comparison — cross-entity comparison keywords.
      4. Factual — default.

    Args:
        question: Raw question string from the user.

    Returns:
        RouterOutput with query_type, confidence, reasoning, keywords_matched.
        This output must NEVER be used as an answer to the user's question.

    Examples:
        >>> r = classify_query("What are Apple's main risk factors?")
        >>> r.query_type
        'factual'

        >>> r = classify_query("What was Apple's total debt?")
        >>> r.query_type
        'numeric'

        >>> r = classify_query("How did Apple revenue trend over the last 3 years?")
        >>> r.query_type
        'trend'
    """
    # ── 1. Strong trend framing (highest priority) ─────────────────────────────
    strong_trend_matches = _match_patterns(question, _STRONG_TREND_PATTERNS)
    if strong_trend_matches:
        logger.debug(
            "Router: trend classification (strong framing) | matches=%s",
            strong_trend_matches,
        )
        return RouterOutput(
            query_type="trend",
            confidence=1.0,
            reasoning=(
                f"Detected explicit time-series framing: {strong_trend_matches}. "
                "Routing to temporal retrieval (Phase 3B)."
            ),
            keywords_matched=strong_trend_matches,
        )

    # ── 2. Numeric check ───────────────────────────────────────────────────────
    numeric_matches = _match_patterns(question, _NUMERIC_PATTERNS)
    if numeric_matches:
        logger.debug("Router: numeric classification | matches=%s", numeric_matches)
        return RouterOutput(
            query_type="numeric",
            confidence=1.0,
            reasoning=(
                f"Detected numeric/financial keyword(s): {numeric_matches}. "
                "Routing to Table Agent (Phase 3B) per Rules §3."
            ),
            keywords_matched=numeric_matches,
        )

    # ── 3. Comparison check ────────────────────────────────────────────────────
    comparison_matches = _match_patterns(question, _COMPARISON_PATTERNS)
    if comparison_matches:
        logger.debug(
            "Router: comparison classification | matches=%s", comparison_matches
        )
        return RouterOutput(
            query_type="comparison",
            confidence=1.0,
            reasoning=(
                f"Detected comparison keyword(s): {comparison_matches}. "
                "Routing to parallel retrieval per entity (Phase 3B)."
            ),
            keywords_matched=comparison_matches,
        )

    # ── 4. Default: factual ────────────────────────────────────────────────────
    logger.debug("Router: factual classification (default)")
    return RouterOutput(
        query_type="factual",
        confidence=0.6,  # lower confidence — no positive keyword signal
        reasoning=(
            "No trend, numeric, or comparison keywords detected. "
            "Defaulting to factual retrieval."
        ),
        keywords_matched=[],
    )


# ── LangGraph node functions ──────────────────────────────────────────────────


def run_router(state: AgentState) -> dict[str, Any]:
    """LangGraph node function for the Router Agent.

    Reads `state["question"]`, runs classify_query(), and returns a partial
    state update dict. LangGraph merges this into the shared AgentState.

    Contract: must return only classification metadata — never an answer.

    Args:
        state: Current AgentState (must contain "question").

    Returns:
        Partial state dict with "query_type" and "router_output" keys.
    """
    question = state["question"]
    logger.info("RouterAgent: classifying question=%r", question[:80])

    router_output = classify_query(question)

    logger.info(
        "RouterAgent: query_type=%s confidence=%.2f reasoning=%r",
        router_output.query_type,
        router_output.confidence,
        router_output.reasoning,
    )

    return {
        "query_type": router_output.query_type,
        "router_output": router_output,
    }


def route_after_retrieval(state: AgentState) -> str:
    """Conditional edge: route to Table Agent if numeric, else Synthesis."""
    query_type = state.get("query_type", "factual")
    if query_type == "numeric":
        return "table"
    return "synthesis"


# ── Graph builder ─────────────────────────────────────────────────────────────


def build_router_graph():  # type: ignore[return]  # noqa: ANN201
    """Build and compile the Phase 3B LangGraph StateGraph.

    Graph topology:
      START → router → retrieval → [conditional] → table → synthesis → END
                                         ↓                ↑
                                         └───────────────┘
    """
    try:
        from langgraph.graph import END, START, StateGraph  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "langgraph is not installed. Run: pip install 'langgraph>=0.2,<0.4'"
        ) from exc

    graph = StateGraph(AgentState)

    # ── Nodes ──────────────────────────────────────────────────────────────────
    from agents.retrieval_agent import run_retrieval
    from agents.table_agent import run_table_agent
    from agents.synthesis_agent import run_synthesis

    graph.add_node("router", run_router)
    graph.add_node("retrieval", run_retrieval)
    graph.add_node("table", run_table_agent)
    graph.add_node("synthesis", run_synthesis)

    # ── Edges ──────────────────────────────────────────────────────────────────
    graph.add_edge(START, "router")
    graph.add_edge("router", "retrieval")

    graph.add_conditional_edges(
        "retrieval",
        route_after_retrieval,
        {
            "table": "table",
            "synthesis": "synthesis",
        },
    )

    graph.add_edge("table", "synthesis")
    graph.add_edge("synthesis", END)

    return graph.compile()

