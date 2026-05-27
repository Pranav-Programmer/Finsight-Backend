# FinSight Backend — Project Structure

## Directory Layout

```
finsight-backend/
├── .amazonq/
│   └── rules/
│       └── memory-bank/          # Amazon Q memory bank documentation
├── eval/
│   ├── create_test_set.py        # Script to generate evaluation test sets
│   ├── ground_truth.json         # Ground truth Q&A pairs for evaluation
│   └── run_eval.py               # RAGAS evaluation runner
├── services/
│   ├── __init__.py               # Package init (re-exports public API)
│   ├── chunker.py                # PDF extraction + text chunking
│   ├── embedding.py              # Gemini embedding (batch + query)
│   ├── generator.py              # LLM answer generation + streaming
│   ├── logger.py                 # structlog configuration + event helpers
│   ├── reranker.py               # Cross-encoder / score-based reranking
│   └── retrieval.py              # Qdrant + BM25 hybrid search
├── .env                          # Local secrets (gitignored)
├── .env.example                  # Template for required env vars
├── .gitignore
├── config.py                     # Pydantic-settings centralised config
├── Dockerfile                    # python:3.11-slim, no torch/CUDA
├── main.py                       # FastAPI app, routes, lifespan
├── models.py                     # Pydantic request/response schemas
├── render.yaml                   # Render deployment blueprint
└── requirements.txt              # Pinned dependencies
```

## Core Components

### main.py — Application Entry Point
- Wires all services together via FastAPI
- Defines all 6 HTTP endpoints
- Contains `lifespan` context manager for startup/shutdown (logging init, Qdrant collection init)
- HTTP timing middleware logs every request's method, path, status, and latency_ms
- `_rag_stream()` async generator implements the full RAG pipeline for /ask

### config.py — Centralised Configuration
- Single `Settings` class extending pydantic-settings `BaseSettings`
- Loads from `.env` file automatically
- All tuneable parameters: chunk size, overlap, top_k values, weights, model names
- `get_settings()` is `@lru_cache` decorated — singleton pattern
- Field validators enforce URL format, log level values, and weight ranges

### models.py — Pydantic Schemas
- `HealthResponse`, `QueryRequest`, `QueryResponse`, `SourceChunk`, `UploadResponse`
- Separate from inline schemas in main.py (AskRequest is defined inline)

### services/ — Service Layer

| Module | Responsibility |
|--------|---------------|
| chunker.py | PDF bytes → plain text (PyPDF2), text → overlapping chunks (LangChain splitter) |
| embedding.py | Chunk list → embedding vectors (Gemini batch), query string → single vector |
| retrieval.py | Qdrant upsert/search, BM25 index build/search, RRF fusion, document CRUD |
| reranker.py | Re-scores retrieved chunks; selects top_k_final for LLM context |
| generator.py | Builds prompt from chunks + query; calls Gemini for streaming/non-streaming answer |
| logger.py | structlog JSON config, in-memory deque (100 events), log_upload_event / log_query_event helpers |

### eval/ — Evaluation Harness
- Uses RAGAS framework for RAG quality metrics
- `ground_truth.json` stores reference Q&A pairs
- `run_eval.py` calls `generate_answer()` (non-streaming) for deterministic evaluation

## Architectural Patterns

### RAG Pipeline Flow
```
PDF Upload:
  file bytes → extract_text_from_pdf() → chunk_document()
             → embed_batch() → upsert_chunks() → build_bm25_index()

Query (/ask SSE stream):
  query → embed_query()
        → hybrid_search() [Qdrant vector search + BM25 + RRF fusion]
        → rerank_chunks()
        → stream_answer() [Gemini SSE]
        → SSE events: sources → tokens → done
```

### Service Isolation
- Each service module is independently importable
- Services communicate via plain Python dicts (chunk dicts with text, doc_id, chunk_id, filename keys)
- No circular dependencies: main.py imports services; services import config only

### Configuration Access Pattern
- All services call `get_settings()` at function call time (not module import time)
- Enables testing with patched settings without module reload

### Streaming Architecture
- `/ask` returns `StreamingResponse` with `text/event-stream` media type
- `_rag_stream()` is an `AsyncGenerator[str, None]`
- SSE format: `data: {json}\n\n` per event
- Sources metadata sent before tokens so client can display citations immediately
- Logging happens after `done` event to capture complete metrics

### Deployment Architecture
- Single Docker container on Render free tier
- External services: Qdrant Cloud (vector DB), Google Gemini API (embeddings + generation)
- BM25 index is in-memory only — rebuilt on each upload, lost on restart
- No persistent local storage (Render ephemeral filesystem)
