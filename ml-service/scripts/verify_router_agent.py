"""
FinLens ml-service — scripts/verify_router_agent.py

Phase 3A smoke test for the Router Agent.

Verifies:
  1. classify_query() (direct function) returns the correct query_type for
     each of the 4 canonical test cases.
  2. build_router_graph().invoke() (full LangGraph graph) returns the same
     query_type, confirming the StateGraph wiring is correct.
  3. RouterOutput schema is populated with non-empty reasoning.

No running server, no database, no OpenAI key required.

Usage:
    cd ml-service
    .venv\\Scripts\\python scripts\\verify_router_agent.py

Exit code: 0 on all passes, 1 on any failure.
"""

from __future__ import annotations

import sys
import os

# Ensure ml-service root is on sys.path when run directly.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SERVICE_ROOT = os.path.dirname(_HERE)
if _SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _SERVICE_ROOT)

import logging
logging.basicConfig(level=logging.WARNING)  # suppress DEBUG noise during tests

from agents import classify_query, build_router_graph
from agents.schemas import RouterOutput

# ── Test cases ────────────────────────────────────────────────────────────────

TEST_CASES: list[tuple[str, str]] = [
    (
        "What are Apple's main risk factors?",
        "factual",
    ),
    (
        "Compare Apple and Microsoft risk factors",
        "comparison",
    ),
    (
        "How did Apple revenue trend over the last 3 years?",
        "trend",
    ),
    (
        "What was Apple's total debt?",
        "numeric",
    ),
]

# ── Additional edge cases ─────────────────────────────────────────────────────

EDGE_CASES: list[tuple[str, str]] = [
    ("What is Apple's net income?", "numeric"),
    ("Compare Apple vs Microsoft gross margin", "numeric"),   # numeric > comparison
    ("How did Apple's earnings grow over time?", "trend"),   # 'over time' is strong trend framing
    ("What are the litigation risks for Tesla?", "factual"),
    ("Contrast Apple and Google cloud revenue", "numeric"),  # numeric > comparison (revenue keyword, no trend framing)
    ("What was Apple's revenue trend over the last 5 years?", "trend"),  # strong trend framing beats numeric
]


# ── Helpers ───────────────────────────────────────────────────────────────────

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
INFO = "\033[94m[INFO]\033[0m"
SEP  = "=" * 60


def check(label: str, got: str, expected: str, output: RouterOutput) -> bool:
    ok = got == expected
    mark = PASS if ok else FAIL
    print(f"{mark} {label}")
    print(f"       query_type={got!r}  (expected {expected!r})")
    print(f"       confidence={output.confidence:.2f}")
    print(f"       reasoning: {output.reasoning}")
    if output.keywords_matched:
        print(f"       keywords:  {output.keywords_matched}")
    return ok


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    print(SEP)
    print("  FinLens Phase 3A -- Router Agent verification")
    print(SEP)

    failures = 0

    # ── Part 1: direct classify_query() ───────────────────────────────────────
    print(f"\n{INFO} Part 1: classify_query() — direct function (no graph)")
    for question, expected in TEST_CASES:
        result = classify_query(question)
        q_short = repr(question)[:60]
        ok = check(f'classify_query({q_short})', result.query_type, expected, result)
        if not ok:
            failures += 1
        print()

    # ── Part 2: full LangGraph graph.invoke() ─────────────────────────────────
    print(f"{INFO} Part 2: build_router_graph().invoke() — full StateGraph")
    try:
        graph = build_router_graph()
    except ImportError as exc:
        print(f"{FAIL} Could not build graph: {exc}")
        print("       Install: pip install 'langgraph>=0.2,<0.4'")
        return 1

    for question, expected in TEST_CASES:
        initial_state = {
            "question": question,
            "company": None,
            "filing_id": None,
            "top_k": 5,
            "min_similarity": 0.40,
        }
        final_state = graph.invoke(initial_state)
        router_out: RouterOutput = final_state.get("router_output")
        got = final_state.get("query_type", "MISSING")
        q_short = repr(question)[:55]
        ok = check(f'graph.invoke({q_short})', got, expected, router_out)
        if not ok:
            failures += 1
        print()

    # ── Part 3: edge cases (classify_query only) ──────────────────────────────
    print(f"{INFO} Part 3: edge cases — priority ordering")
    for question, expected in EDGE_CASES:
        result = classify_query(question)
        q_short = repr(question)[:55]
        ok = check(f'edge: {q_short}', result.query_type, expected, result)
        if not ok:
            failures += 1
        print()

    # ── Part 4: schema validation ─────────────────────────────────────────────
    print(f"{INFO} Part 4: RouterOutput schema validation")
    for question, _ in TEST_CASES:
        result = classify_query(question)
        q_short = repr(question)[:55]
        try:
            dumped = result.model_dump()
            assert "query_type" in dumped
            assert "confidence" in dumped
            assert "reasoning" in dumped
            assert isinstance(dumped["keywords_matched"], list)
            assert len(result.reasoning) > 0, "reasoning must not be empty"
            print(f"{PASS} schema OK for {q_short}")
        except (AssertionError, Exception) as exc:
            print(f"{FAIL} schema check failed for {q_short}: {exc}")
            failures += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print(SEP)
    if failures == 0:
        print("[PASS] All checks passed -- Phase 3A Router Agent verified.")
        print()
        print("  [OK] classify_query() returns correct query_type for all 4 cases")
        print("  [OK] LangGraph graph.invoke() returns same classification")
        print("  [OK] Edge cases respect numeric > comparison > trend priority")
        print("  [OK] RouterOutput schema is fully populated with reasoning")
    else:
        print(f"[FAIL] {failures} check(s) failed.")
    print(SEP)

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
