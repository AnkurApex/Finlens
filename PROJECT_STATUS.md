# FinLens Project Status

## Completed Scope

- Phase 1: ingestion foundation, PostgreSQL + pgvector schema, PDF/HTML filing ingestion, real AAPL smoke test.
- Phase 2: FastAPI `/query` single-agent RAG prototype with cited extractive fallback.
- Phase 3: Router, hybrid Retrieval Agent, Table Agent, Synthesis Agent, and LangGraph wiring verification.
- Phase 4: golden dataset and local eval harness with dense-vs-hybrid context metrics.
- Phase 5: Spring Boot API gateway scaffold, Langfuse tracing adapter, semantic cache module.
- Phase 6: Dockerfiles, Compose app profile, final verification script, portfolio documentation.

## Verified Commands

```powershell
cd D:\FinLens
docker compose up -d
.\ml-service\.venv\Scripts\python.exe ml-service\scripts\verify_all.py
```

For the live Phase 2 endpoint:

```powershell
cd D:\FinLens\ml-service
$env:PYTHONPATH="D:\FinLens\ml-service"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe scripts\verify_query_endpoint.py
```

## Known Limitations

- Maven is not installed on the current machine, so the Spring Boot gateway was scaffold-verified but not locally compiled here.
- The eval harness currently uses local proxy metrics. Full RAGAS judge metrics require LLM judge credentials.
- The corpus is still small and AAPL-focused; expand to 15-20 filings before treating metrics as meaningful.
- Docker Compose defaults to database-only. Use `docker compose --profile app up --build` to start all services.
