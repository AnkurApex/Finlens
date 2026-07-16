# FinLens

FinLens is a portfolio-grade, multi-agent financial filing QA system for SEC 10-K/10-Q documents. It answers questions with grounded citations, routes numeric questions through table-aware logic, and avoids guessing when evidence is insufficient.

## Why This Project Exists

Financial filings are long, dense, and full of tables. A basic RAG pipeline can retrieve relevant text, but it often fails on numeric questions because table rows and columns get flattened into ambiguous prose. FinLens is built to show a stronger pattern: route the question, retrieve evidence, handle tables separately, synthesize only from grounded context, and return citations every time.

## What It Can Do

- Ingest SEC filings into PostgreSQL with pgvector embeddings.
- Search filings using dense vector retrieval, BM25 keyword retrieval, and reciprocal rank fusion.
- Classify questions as factual, comparison, trend, or numeric.
- Route numeric questions to a Table Agent instead of free-text generation.
- Return citation metadata with `chunk_id`, `filing_id`, and `page_no`.
- Refuse to answer when grounded evidence is missing.
- Run local evaluation over a golden dataset.
- Expose a FastAPI ML service and a Spring Boot API gateway scaffold.

## Current Status

This repository is complete as a portfolio MVP.

| Phase | Status | Result |
|---|---|---|
| Phase 1 | Complete | Ingestion foundation, PostgreSQL + pgvector, real AAPL filing smoke test |
| Phase 2 | Complete | FastAPI `/query` endpoint with cited extractive fallback |
| Phase 3 | Complete | Router, Retrieval, Table, Synthesis agents, LangGraph verification |
| Phase 4 | Complete | Golden dataset + local eval harness |
| Phase 5 | Scaffolded | Spring Boot gateway, Langfuse adapter, semantic cache module |
| Phase 6 | Complete | Dockerfiles, Compose profile, verification scripts, docs polish |

## Architecture

```text
User / API Client
      |
      v
Spring Boot API Gateway
      |
      v
FastAPI ML Service
      |
      v
Router Agent
  | factual / trend / comparison       | numeric
  v                                    v
Retrieval Agent                        Table Agent
(pgvector + BM25 + RRF)                (structured table_json only)
      |                                |
      v                                v
Synthesis Agent  <---------------------
      |
      v
Cited answer or explicit refusal
```

## Tech Stack

| Layer | Technology |
|---|---|
| API gateway | Spring Boot, WebClient |
| ML service | Python, FastAPI |
| Agent orchestration | LangGraph |
| Vector database | PostgreSQL + pgvector |
| Dense retrieval | `BAAI/bge-large-en-v1.5` embeddings |
| Sparse retrieval | BM25 via `rank_bm25` |
| Fusion | Reciprocal Rank Fusion (`rrf_score`) |
| Table QA | TAPAS / structured `table_json` path |
| Evaluation | Golden dataset + local context metrics; RAGAS-ready |
| Observability | Langfuse adapter scaffold |
| Deployment | Docker Compose profiles |

## Repository Structure

```text
finlens/
├── api-gateway/              # Spring Boot API gateway scaffold
├── db/                       # PostgreSQL + pgvector schema
├── ml-service/
│   ├── agents/               # Router, Retrieval, Table, Synthesis agents
│   ├── api/                  # FastAPI /query schemas and route
│   ├── eval/                 # Golden dataset and eval harness
│   ├── ingestion/            # Filing parser and ingestion script
│   ├── observability/        # Langfuse adapter
│   ├── retrieval/            # pgvector, BM25, hybrid search, cache
│   └── scripts/              # Verification scripts
├── scripts/                  # Root-level DB/download/query utilities
├── docker-compose.yml
├── PROJECT_STATUS.md
└── README.md
```

## Quickstart

### 1. Start PostgreSQL + pgvector

```powershell
cd D:\FinLens
docker compose up -d
```

Verify the database:

```powershell
.\ml-service\.venv\Scripts\python.exe scripts\verify_pgvector.py
```

### 2. Start the FastAPI ML service

```powershell
cd D:\FinLens\ml-service
$env:PYTHONPATH="D:\FinLens\ml-service"
$env:POSTGRES_HOST="127.0.0.1"
$env:POSTGRES_PASSWORD="finlens_secret"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open the API docs:

```text
http://127.0.0.1:8000/docs
```

### 3. Test `/query`

Use Swagger UI or curl:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/query" `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What are Apple's main risk factors?\",\"top_k\":3,\"company\":\"Apple Inc.\",\"filing_id\":\"AAPL_10K_2025\",\"min_similarity\":0.35}"
```

Expected response shape:

```json
{
  "answer": "...",
  "citations": [
    {
      "chunk_id": "...",
      "filing_id": "AAPL_10K_2025",
      "company": "Apple Inc.",
      "page_no": 28,
      "similarity": 0.6274,
      "excerpt": "..."
    }
  ],
  "query_type": "factual",
  "model_used": "extractive-fallback",
  "retrieval_count": 3,
  "warning": null
}
```

## Verification

Run the full local verification suite:

```powershell
cd D:\FinLens
.\ml-service\.venv\Scripts\python.exe ml-service\scripts\verify_all.py
```

This checks:

- pgvector schema and similarity search
- Router Agent classification
- Retrieval Agent dense/BM25/RRF behavior
- Table Agent refusal and grounded numeric behavior
- Synthesis citation enforcement
- Eval harness
- Phase 5 scaffold files

Run the live API check while FastAPI is running:

```powershell
cd D:\FinLens\ml-service
.\.venv\Scripts\python.exe scripts\verify_query_endpoint.py
```

## Example Query

Question:

```text
What are Apple's main risk factors?
```

FinLens returns relevant filing excerpts and citations, including page numbers and chunk IDs. With no OpenAI key configured, it uses `extractive-fallback`, which is intentionally conservative and grounded.

## Environment Variables

Copy the example file:

```powershell
cd D:\FinLens\ml-service
copy .env.example .env
```

Important values:

```env
POSTGRES_HOST=127.0.0.1
POSTGRES_DB=finlens
POSTGRES_USER=finlens
POSTGRES_PASSWORD=finlens_secret
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
EMBEDDING_DIMENSION=1024
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
```

`OPENAI_API_KEY` is optional. If it is blank, FinLens uses grounded extractive answers instead of LLM synthesis.

## Evaluation

Run:

```powershell
cd D:\FinLens\ml-service
.\.venv\Scripts\python.exe -m eval.run_ragas
```

The current harness writes `ml-service/eval/eval_report.md` using local proxy metrics. Full RAGAS faithfulness and answer relevancy can be enabled later with an LLM judge key.

## Spring Boot Gateway

The gateway scaffold exposes:

```text
POST /api/query
GET  /api/filings
GET  /api/eval-report
```

Maven is required to compile it:

```powershell
cd D:\FinLens\api-gateway
mvn test
mvn package
```

## Docker

Database only:

```powershell
docker compose up -d
```

Full app profile:

```powershell
docker compose --profile app up --build
```

## Known Limitations

- The current local corpus is small and AAPL-focused.
- Spring Boot gateway is scaffolded; compile it after installing Maven.
- Full RAGAS metrics require an LLM judge key.
- Extractive fallback is safe but less polished than LLM synthesis.
- Production readiness would require auth, rate limits, scheduled ingestion, monitoring, backups, and a larger eval set.

## Interview Talking Points

- Why pgvector instead of a managed vector DB: cost, SQL-native filtering, no vendor lock-in.
- Why hybrid retrieval: dense search catches semantic matches; BM25 catches exact financial terms.
- Why a Table Agent: numeric answers should come from structured table evidence, not generated prose.
- Why forced citations: an answer without `chunk_id` and `page_no` is treated as a failed response.
- Why eval matters: retrieval quality must be measured, not guessed.

## License

Portfolio project. Add a license before using commercially.
