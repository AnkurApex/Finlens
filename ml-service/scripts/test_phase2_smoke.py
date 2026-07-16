"""
Phase 2 smoke test -- no Docker needed.
Run from: d:\\Finlens\\ml-service
  .venv\\Scripts\\python.exe scripts\\test_phase2_smoke.py
"""
import sys
import os

# Ensure ml-service is on the path
ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

# ── 1. Verify schema imports ──────────────────────────────────────────────────
from api.schemas import QueryRequest, QueryResponse, Citation, ErrorResponse

req = QueryRequest(question="What are Apple's risk factors?", top_k=5)
assert req.question == "What are Apple's risk factors?"
assert req.top_k == 5
assert req.min_similarity == 0.40
assert req.company is None         # optional, defaults to None
assert req.filing_id is None       # optional, defaults to None

# Verify filtering fields are accepted
req_filtered = QueryRequest(
    question="What are Apple's risk factors?",
    company="Apple Inc.",
    filing_id="AAPL_10K_2025",
)
assert req_filtered.company == "Apple Inc."
assert req_filtered.filing_id == "AAPL_10K_2025"
print("[PASS] QueryRequest schema OK (incl. filing_id filter)")

# ── 2. Verify LLM factory returns ExtractiveProvider when no key ──────────────
os.environ.pop("OPENAI_API_KEY", None)  # ensure no key

from llm.interface import build_llm_provider, ExtractiveProvider
provider = build_llm_provider()
assert isinstance(provider, ExtractiveProvider)
assert provider.model_name == "extractive-fallback"
print("[PASS] build_llm_provider -> ExtractiveProvider (no key)")

# -- 3. Verify extractive answer builder ---------------------------------------
chunks_dicts = [
    {"filing_id": "AAPL_10K_2025", "company": "Apple Inc.", "page_no": 15,
     "raw_text": "Item 1A. Risk Factors The following summarizes factors that could have a material adverse effect..."},
    {"filing_id": "AAPL_10K_2025", "company": "Apple Inc.", "page_no": 36,
     "raw_text": "Financial Risks The Company's net sales and gross margins are subject to volatility..."},
]
answer = provider.build_answer("What are Apple's risk factors?", chunks_dicts)
assert "Apple Inc." in answer
assert "p.15" in answer
assert "p.36" in answer
print("[PASS] ExtractiveProvider.build_answer() OK")
print("       Sample answer head:", answer.splitlines()[0])

# ── 4. Verify Citation schema enforces required fields ─────────────────────────
cit = Citation(
    chunk_id="abc-123",
    filing_id="AAPL_10K_2025",
    company="Apple Inc.",
    page_no=15,
    similarity=0.6623,
    excerpt="Item 1A. Risk Factors...",
)
assert cit.page_no == 15
assert cit.similarity == 0.6623
print("[PASS] Citation schema OK")

# ── 5. Verify full QueryResponse with citations ────────────────────────────────
resp = QueryResponse(
    answer=answer,
    citations=[cit],
    query_type="factual",
    model_used="extractive-fallback",
    retrieval_count=2,
)
assert len(resp.citations) == 1
assert resp.query_type == "factual"
resp_dict = resp.model_dump()
assert "citations" in resp_dict
assert resp_dict["citations"][0]["page_no"] == 15
print("[PASS] QueryResponse schema + model_dump() OK")

# ── 6. Verify numeric detection path ─────────────────────────────────────────
from api.query import _is_numeric_question
assert _is_numeric_question("What was Apple's total revenue in FY2025?")
assert _is_numeric_question("How much cash did Apple have?")
assert not _is_numeric_question("What are Apple's main risk factors?")
assert not _is_numeric_question("Describe Apple's litigation risks.")
print("[PASS] Numeric question detection OK")

# ── 7. Verify ErrorResponse schema ────────────────────────────────────────────
err = ErrorResponse(status="retrieval_error", reason="Connection refused")
assert err.status == "retrieval_error"
print("[PASS] ErrorResponse schema OK")

print()
print("=" * 55)
print("All Phase 2 unit tests PASSED (no Docker needed)")
print("=" * 55)
print()
print("To run the full end-to-end live verification:")
print("  1. docker compose up -d          (from repo root)")
print("  2. uvicorn main:app --reload --port 8000")
print("  3. .venv\\Scripts\\python scripts\\verify_query_endpoint.py")
print()
print("The live script checks:")
print("  - /health reports extractive-fallback (no key needed)")
print("  - /query returns cited AAPL_10K_2025 chunks")
print("  - filing_id filter scopes retrieval to a single filing")
print("  - insufficient and numeric_warning paths work")
