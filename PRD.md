# FinLens — PRD (Product Requirements Document)

## 1. One-Line Pitch
A multi-agent AI system that answers questions about regulatory/financial filings (10-K, 10-Q) with grounded, page-cited answers — no hallucinated numbers.

## 2. Problem Statement
Analysts, students, and retail investors need to pull specific facts (debt figures, risk factors, litigation details) out of long, dense regulatory filings. Reading a 200-page 10-K manually is slow. Generic ChatGPT-style RAG tools fail specifically on **numeric/table queries** — naive chunking destroys row/column relationships in financial tables, so the LLM either fabricates a plausible-sounding number or misreads the table. FinLens exists to solve exactly this failure mode.

## 3. Target Users
- Primary: the builder's own portfolio/interview audience (recruiters, engineering panels) — this is a **credibility artifact**, not a commercial product.
- Secondary (realistic persona for the demo): a junior equity research analyst or finance student who needs to compare filings across 2-3 companies quickly.

## 4. Core Features (MVP scope)
1. **Natural language query endpoint** — ask a question about ingested filings, get a synthesized answer.
2. **Router Agent** — classifies query as factual / comparison / trend / numeric, and routes accordingly.
3. **Hybrid Retrieval** — dense (pgvector embeddings) + sparse (BM25) with reciprocal rank fusion.
4. **Table Agent** — numeric queries are answered from structured extracted tables, never free-text generation.
5. **Forced citation** — every answer includes filing name + page number (Pydantic-enforced structured output).
6. **Multi-entity comparison** — "compare debt covenants of Company A vs B" triggers parallel retrieval + synthesis.
7. **Eval dashboard/report** — RAGAS scores (faithfulness, answer relevancy, context precision/recall) surfaced via `GET /api/eval-report`.
8. **Observability** — every agent hop traced in Langfuse; cost + latency per query visible.
9. **Semantic caching** — near-duplicate queries served from cache; cache hit rate logged.

## 5. Non-Goals (v1)
- No investment advice / recommendations — factual retrieval only.
- No real-time filing ingestion pipeline (batch ingestion of a fixed 15-20 company corpus is enough).
- No user auth/multi-tenancy — single-user demo scope.
- BSE/NSE (Indian filings) is a stretch goal, not MVP — start with SEC EDGAR only.

## 6. Success Metrics
- RAGAS faithfulness score improvement: hybrid retrieval vs dense-only baseline (must have a real before/after number).
- Context precision/recall documented on a hand-built 50-100 question golden dataset.
- Cache hit rate and cost-per-query numbers from Langfuse.
- Demo: a comparison query across 2 companies returns a coherent, correctly-cited answer live.

## 7. Key User Stories
- As an analyst, I ask "What was Company X's total long-term debt as of the most recent fiscal year?" and get a page-cited exact figure, not a paraphrase.
- As an analyst, I ask "Compare the risk factors of Company A and Company B" and get a structured side-by-side synthesis pulling from both filings.
- As the developer, I can hit `/api/eval-report` and see faithfulness/precision/recall numbers to defend the system in an interview.

## 8. Risks / Open Questions
- Table extraction quality from messy PDFs is the biggest technical risk — budget real time for this in Weeks 1-2.
- RAGAS scoring needs an LLM judge — factor in API cost when running the full eval set repeatedly.
