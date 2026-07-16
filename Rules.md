# FinLens — Rules.md
Boundaries for any AI coding assistant (Claude Code / Cursor / Windsurf) working on this repo.

## 1. Libraries — Use
- Backend/API: Spring Boot (Java), WebClient for inter-service calls
- Agent orchestration: LangGraph (conditional edges for routing, not a plain chain)
- Vector store: PostgreSQL + pgvector — never swap for Pinecone/Weaviate without explicit discussion (cost + SQL-native filtering is a stated design decision)
- Embeddings: bge-large / e5-large via HuggingFace
- Sparse retrieval: rank_bm25 (or Elasticsearch-lite only if bm25 proves insufficient)
- Structured output: Pydantic schemas for every agent-to-agent and final response payload
- Eval: RAGAS — do not hand-roll a custom eval metric as a substitute
- Observability: Langfuse — every agent hop must emit a trace

## 2. Libraries — Avoid
- No managed vector DB (Pinecone etc.) — contradicts the stated cost/no-lock-in design decision
- No LangChain "stuff everything into one prompt" single-chain RAG as the final architecture — that's the Week 3-4 throwaway prototype only, not the shipped system
- No flattening of tables into plain text during ingestion — must preserve row/column structure as JSON

## 3. Non-Negotiable Behavioral Rules
- **Numeric queries must never be answered by free-text generation.** They are always routed through the Table Agent. If Table Agent cannot find a grounded value, the system must say so — it must not guess.
- **Every synthesized answer must include chunk_id + page_no citation.** A response without citation metadata is a failed response, not a shortcut.
- Comparison queries must trigger separate retrieval calls per entity — never merge entities into a single retrieval call and hope the LLM disambiguates.

## 4. Error Handling
- Ingestion failures (malformed PDF, unparseable table) must be logged with the filing ID, not silently skipped.
- If hybrid retrieval returns zero relevant chunks above a similarity threshold, return "insufficient grounded information" rather than letting Synthesis Agent hallucinate.
- All FastAPI endpoints must return structured error responses (status + reason), not raw stack traces.

## 5. Coding Conventions
- Java: package root `com.finlens`, standard Spring layering (controller → service → repository), DTOs separate from internal models.
- Python: full type hints, Pydantic v2 models for all agent I/O, one responsibility per agent file.
- Commit discipline: one feature/agent per PR-sized commit — this repo is a portfolio artifact, commit history is part of the story.

## 6. Documentation Discipline
- Every non-obvious design decision (why pgvector, why router agent, why hybrid retrieval) must be written down in README as it's made — don't reconstruct reasoning at Week 11.
- Log every eval failure case as it's discovered — this feeds the "Known Limitations" README section directly.
