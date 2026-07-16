# FinLens — Architecture.md

## 1. Tech Stack
| Layer | Choice | Why |
|---|---|---|
| API Gateway | Spring Boot (Java) | Polyglot differentiator vs Python-only comparable projects; also plays to existing Java strength |
| ML Service | Python + FastAPI + LangGraph | Agent orchestration, model access |
| Vector Store | PostgreSQL + pgvector | Cost, SQL-native filtering (company/date WHERE clauses), no vendor lock-in |
| Sparse Retrieval | BM25 (`rank_bm25`) | Combined with dense via reciprocal rank fusion |
| Embeddings | bge-large or e5-large (HF) | Strong open-weight retrieval embeddings |
| Table QA | HF Table QA model | Grounds numeric answers in actual cells, not generated text |
| Eval | RAGAS | Faithfulness, answer relevancy, context precision/recall |
| Observability | Langfuse | Trace every agent hop, token cost, latency |
| Deployment | Docker Compose → Railway/Render | Free-tier friendly |

## 2. Repo Structure
```
finlens/
├── api-gateway/                 # Spring Boot service
│   ├── src/main/java/com/finlens/
│   │   ├── controller/          # REST endpoints
│   │   ├── service/             # Business logic, calls Python service
│   │   ├── model/                # DTOs
│   │   └── config/               # Security, CORS, WebClient config
│   └── pom.xml
├── ml-service/                   # Python FastAPI + LangGraph
│   ├── agents/
│   │   ├── router_agent.py
│   │   ├── retrieval_agent.py
│   │   ├── table_agent.py
│   │   └── synthesis_agent.py
│   ├── ingestion/
│   │   ├── pdf_parser.py         # layout-aware chunking
│   │   ├── ner_extractor.py
│   │   └── classifier.py         # zero-shot section tagging
│   ├── retrieval/
│   │   ├── hybrid_search.py
│   │   └── embeddings.py
│   ├── eval/
│   │   ├── golden_dataset.json
│   │   ├── run_ragas.py
│   │   └── eval_report.md
│   ├── observability/langfuse_config.py
│   ├── main.py
│   └── requirements.txt
├── db/init.sql                   # pgvector schema
├── docker-compose.yml
└── README.md
```

## 3. System Data Flow
```
User Query (Spring Boot API)
        │
        ▼
Router Agent ──> classifies: factual / comparison / trend / numeric
        │
        ├──> Retrieval Agent ──> hybrid search (pgvector dense + BM25 sparse) ──> reranked chunks (+ filing/page metadata)
        │
        ├──> Table Agent (if numeric) ──> Table QA on extracted structured tables
        │
        ▼
Synthesis Agent ──> composes answer, FORCES citation of chunk_id + page_no
        │
        ▼
Response → Spring Boot ──> logged to Langfuse ──> returned to user
```

## 4. Component Responsibilities
- **api-gateway (Spring Boot)**: public REST surface, request validation, calls ml-service via WebClient, no business/AI logic lives here.
- **Router Agent**: single job — classify query type; must never itself answer.
- **Retrieval Agent**: hybrid dense+sparse search, returns ranked chunks with metadata, never generates prose.
- **Table Agent**: only invoked for numeric queries; reads structured JSON tables (extracted at ingestion, not flattened text).
- **Synthesis Agent**: final composer; enforced Pydantic schema output including citations — a response without a valid citation is a bug, not an edge case.

## 5. Data Model (pgvector `chunks` table)
`id, filing_id, company, section_type, page_no, embedding, raw_text, is_table (bool)`

## 6. Non-Functional Requirements
- p95 query latency target: log and report, no hard SLA needed for portfolio scope.
- Every LLM call must be traced (Langfuse) — no untraced agent hops.
- Semantic cache checked before any full pipeline run.
