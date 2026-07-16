# FinLens — Phases.md
Feed one phase at a time to the AI coding tool. Do not start Phase N+1 until Phase N's milestone is verified.

## Phase 1 — Ingestion Foundation (Weeks 1-2)
- Set up pgvector in Docker; design `chunks` schema (id, filing_id, company, section_type, page_no, embedding, raw_text)
- Build PDF parser (`unstructured` or `pymupdf`) — layout-aware, tables flagged separately from prose
- Pull 15-20 real 10-K/10-Q filings from SEC EDGAR
- Chunk + embed (bge-large/e5-large) + insert into pgvector
- **Milestone:** raw SQL cosine-similarity query returns sensible chunks

## Phase 2 — Single-Agent RAG Prototype (Weeks 3-4)
- FastAPI `/query` endpoint: embed → top-k retrieval → prompt → LLM answer
- No agents yet — prove the pipe works end-to-end
- Add citation formatting (source + page number in every response)
- **Milestone:** "what are Company X's main risk factors" returns a grounded, cited answer

## Phase 3 — Multi-Agent Refactor (Weeks 5-7) — core differentiator, do not rush
- Router Agent (LangGraph conditional edges, query classification)
- Retrieval Agent: add BM25 + reciprocal rank fusion alongside dense search
- Table Agent: integrate HF Table QA, extract tables as structured JSON at ingestion
- Synthesis Agent: enforce citation via Pydantic structured output
- Zero-shot classification for auto section tagging (risk factor / litigation / related-party)
- NER for entities (company names, dollar amounts, dates)
- **Milestone:** comparison query correctly routes through multiple retrieval calls and synthesizes coherently

## Phase 4 — Eval Harness (Week 8)
- Hand-write 50-100 question golden dataset (factual/numeric/comparison), verified against source PDFs
- Wire RAGAS: faithfulness, answer relevancy, context precision, context recall
- Baseline (dense-only) vs hybrid retrieval, log score delta
- Document every failure case → feeds README "Known Limitations"
- **Milestone:** a real number — "hybrid retrieval improved context precision from X% to Y%"

## Phase 5 — Spring Boot Layer + Observability (Weeks 9-10)
- Spring Boot REST API wrapping ml-service (WebClient)
- Endpoints: `POST /api/query`, `GET /api/filings`, `GET /api/eval-report`
- Langfuse integration — trace every agent hop, log token cost + latency
- Semantic caching (near-duplicate detection before full pipeline re-run), log cache hit rate
- **Milestone:** cost-per-query number and cache hit rate number exist

## Phase 6 — Deploy, Polish, Document (Weeks 11-12)
- Dockerize both services, deploy on Railway/Render free tier
- Write README as a product page: problem statement, architecture diagram, eval results with graphs, known limitations, design decisions
- Record 3-minute demo video (comparison query + citation trail)
- Stretch: add BSE/NSE as second data source, mention as "multi-market extension"
