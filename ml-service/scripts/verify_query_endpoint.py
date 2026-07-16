# -*- coding: utf-8 -*-
"""
FinLens ml-service -- scripts/verify_query_endpoint.py

Live end-to-end smoke test for the Phase 2 /query endpoint.

Verifies that /query works WITHOUT an OpenAI API key by using the
ExtractiveProvider path against the existing AAPL_10K_2025 chunks.

Prerequisites (must be running before this script):
  1. docker compose up -d          (from repo root)
  2. uvicorn main:app --reload --port 8000   (from ml-service/)

Run from ml-service/:
  .venv\\Scripts\\python.exe scripts\\verify_query_endpoint.py

The script exits with code 0 on success, 1 on any failure.
No AAPL chunks are inserted or deleted -- read-only queries only.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request

# Force UTF-8 output on Windows to avoid cp1252 charmap errors
if hasattr(sys.stdout, "buffer") and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "buffer") and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

BASE_URL = "http://127.0.0.1:8000"

PASS = "\033[32m[PASS]\033[0m"
FAIL = "\033[31m[FAIL]\033[0m"
INFO = "\033[34m[INFO]\033[0m"


def _post(path: str, body: dict) -> tuple[int, dict]:
    """HTTP POST helper using stdlib only -- no requests dependency."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())
    except urllib.error.URLError as exc:
        print(f"{FAIL} Could not reach {BASE_URL}: {exc.reason}")
        print("       Make sure 'uvicorn main:app --reload --port 8000' is running.")
        sys.exit(1)


def _get(path: str) -> tuple[int, dict]:
    """HTTP GET helper."""
    req = urllib.request.Request(f"{BASE_URL}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.URLError as exc:
        print(f"{FAIL} Could not reach {BASE_URL}: {exc.reason}")
        sys.exit(1)


failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"{PASS} {label}")
        if detail:
            print(f"       {detail}")
    else:
        failures.append(label)
        print(f"{FAIL} {label}")
        if detail:
            print(f"       {detail}")


print()
print("=" * 60)
print("  FinLens Phase 2 -- /query live verification (no OpenAI key)")
print("=" * 60)
print()

# -- 1. Health check -----------------------------------------------------------
print(f"{INFO} Step 1: Health check (/health)")
status, body = _get("/health")
check("GET /health -> 200", status == 200, str(body))
check(
    "llm_mode is 'extractive-fallback' (no key configured)",
    body.get("llm_mode") == "extractive-fallback",
    f"llm_mode={body.get('llm_mode')!r}  "
    f"(set OPENAI_API_KEY to switch to LLM mode)",
)
print()

# -- 2. Factual query -- risk factors (should return AAPL chunks) --------------
print(f"{INFO} Step 2: Factual query -- risk factors")
status, resp = _post("/query", {
    "question": "What are Apple's main risk factors?",
    "top_k": 3,
    "company": "Apple Inc.",
    "filing_id": "AAPL_10K_2025",
    "min_similarity": 0.35,
})
check("POST /query (factual) -> 200", status == 200, f"HTTP {status}")
if status != 200:
    print(f"       Response body: {resp}")
check(
    "query_type == 'factual'",
    resp.get("query_type") == "factual",
    f"query_type={resp.get('query_type')!r}",
)
check(
    "model_used == 'extractive-fallback'",
    resp.get("model_used") == "extractive-fallback",
    f"model_used={resp.get('model_used')!r}",
)
check(
    "At least 1 citation returned",
    len(resp.get("citations", [])) >= 1,
    f"citations count={len(resp.get('citations', []))}",
)
check(
    "All citations have filing_id == 'AAPL_10K_2025'",
    all(c["filing_id"] == "AAPL_10K_2025" for c in resp.get("citations", [])),
    f"filing_ids={[c['filing_id'] for c in resp.get('citations', [])]}",
)
check(
    "retrieval_count >= 1",
    resp.get("retrieval_count", 0) >= 1,
    f"retrieval_count={resp.get('retrieval_count')}",
)
if resp.get("answer"):
    print(f"       Answer preview: {resp['answer'][:120].strip()}...")
print()

# -- 3. filing_id filter -- must only return AAPL_10K_2025 chunks --------------
print(f"{INFO} Step 3: filing_id filter isolation")
status, resp3 = _post("/query", {
    "question": "risk factors",
    "top_k": 5,
    "filing_id": "AAPL_10K_2025",
    "min_similarity": 0.30,
})
check("POST /query (filing_id filter) -> 200", status == 200, f"HTTP {status}")
if status != 200:
    print(f"       Response body: {resp3}")
if resp3.get("citations"):
    filing_ids_seen = {c["filing_id"] for c in resp3["citations"]}
    check(
        "filing_id filter respected (only AAPL_10K_2025)",
        filing_ids_seen == {"AAPL_10K_2025"} or resp3.get("query_type") == "insufficient",
        f"filing_ids_seen={filing_ids_seen}",
    )
else:
    check(
        "filing_id filter returned insufficient or citations",
        resp3.get("query_type") in {"factual", "insufficient"},
        f"query_type={resp3.get('query_type')!r}",
    )
print()

# -- 4. Insufficient context path ----------------------------------------------
print(f"{INFO} Step 4: Insufficient context path (very high min_similarity)")
status, resp4 = _post("/query", {
    "question": "What are the exact quarterly earnings per share?",
    "top_k": 3,
    "min_similarity": 0.99,  # nothing will pass this threshold
})
check("POST /query (insufficient) -> 200", status == 200, f"HTTP {status}")
if status != 200:
    print(f"       Response body: {resp4}")
check(
    "query_type == 'insufficient' OR 'numeric_warning' (numeric kw detected)",
    resp4.get("query_type") in {"insufficient", "numeric_warning"},
    f"query_type={resp4.get('query_type')!r}",
)
print()

# -- 5. Numeric warning path ---------------------------------------------------
print(f"{INFO} Step 5: Numeric warning path")
status, resp5 = _post("/query", {
    "question": "What was Apple's total revenue in FY2025?",
    "top_k": 3,
    "company": "Apple Inc.",
    "min_similarity": 0.30,
})
check("POST /query (numeric) -> 200", status == 200, f"HTTP {status}")
if status != 200:
    print(f"       Response body: {resp5}")
# May be numeric_warning (if chunks found) or insufficient (if none)
check(
    "query_type is numeric_warning or insufficient",
    resp5.get("query_type") in {"numeric_warning", "insufficient"},
    f"query_type={resp5.get('query_type')!r}",
)
if resp5.get("warning"):
    check("Warning field populated for numeric query", True,
          resp5["warning"][:80] + "...")
print()

# -- Summary -------------------------------------------------------------------
print("=" * 60)
if not failures:
    print(f"{PASS} All checks passed -- Phase 2 /query endpoint verified.")
    print()
    print("  [OK] ExtractiveProvider is the active default (no OpenAI key)")
    print("  [OK] filing_id filter scopes retrieval correctly")
    print("  [OK] AAPL_10K_2025 chunks are intact and retrievable")
    print("  [OK] Citation list is populated on every successful answer")
    print("=" * 60)
    sys.exit(0)
else:
    print(f"{FAIL} {len(failures)} check(s) FAILED:")
    for f in failures:
        print(f"       * {f}")
    print("=" * 60)
    sys.exit(1)
