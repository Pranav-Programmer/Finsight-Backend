# FinSight Backend — Development Guidelines

## Code Quality Standards

### Module Header Convention
Every service module opens with a triple-quoted docstring that includes:
- Module path and name on the first line
- One-line description
- A "Public API" or "Algorithm" section listing exported functions with signatures and return types

```python
"""
services/embedding.py
---------------------
Gemini text embedding via the google-genai SDK (v1 API).

Public API
----------
embed_text(text)       → list[float]
embed_batch(texts)     → list[list[float]]
"""
```

### Future Annotations
All modules use `from __future__ import annotations` as the first import to enable PEP 604 union type syntax (`str | None`, `list[float] | list[list[float]]`) on Python 3.11.

### Section Separators
Code is divided into clearly labelled sections using banner comments:
```python
# ── Module-level singletons ──────────────────────────────────────────────────
# ── Constants ────────────────────────────────────────────────────────────────
# ── Internal helpers ─────────────────────────────────────────────────────────
# ── Public API ───────────────────────────────────────────────────────────────
```
For larger modules, major sections use double-line banners:
```python
# ═════════════════════════════════════════════════════════════════
# PART A — Qdrant Cloud
# ═════════════════════════════════════════════════════════════════
```

### Naming Conventions
- Module-level private constants: `_UPPER_SNAKE_CASE` (e.g. `_MAX_RETRIES`, `_BATCH_SIZE`)
- Module-level private singletons: `_lower_snake_case` (e.g. `_client`, `_settings`, `_qdrant`)
- Public functions: `lower_snake_case`
- Private helpers: `_lower_snake_case` prefix
- Pydantic models: `PascalCase`
- Log event keys: `snake_case` strings (e.g. `"embedding_retry"`, `"bm25_index_built"`)

### Type Annotations
All public functions have full type annotations on parameters and return types. Internal helpers are also annotated. Use `list[dict[str, Any]]` for chunk collections throughout.

---

## Structural Conventions

### Module-Level Singletons
Expensive objects (API clients, tokenisers, settings) are instantiated once at module level, not inside functions:
```python
_settings = get_settings()
_client = genai.Client(api_key=_settings.gemini_api_key, ...)
_ENCODING = tiktoken.get_encoding("cl100k_base")
```

### Settings Access Pattern
`get_settings()` is called at module level into `_settings`, then `_settings.field` is used throughout. Never call `get_settings()` inside a hot loop.

### Chunk Dict Schema
The canonical chunk dict used across all services:
```python
{
    "chunk_id":    "{doc_id}_chunk_{index}",   # str
    "doc_id":      str,
    "filename":    str,
    "text":        str,
    "token_count": int,
    "chunk_index": int,
}
```
Retrieval adds `semantic_score` or `bm25_score`; reranker adds `reranker_score`; RRF fusion replaces individual scores with `rrf_score`.

### Public vs Private Separation
Each service module has a clear `# ── Public API ──` section. Internal helpers are prefixed with `_` and placed above the public section. The `services/__init__.py` is intentionally minimal (single comment line).

---

## Docstring Standards

### Google-style Docstrings
All public functions use Google-style docstrings with Args, Returns, and Raises sections:
```python
def embed_text(text: str) -> list[float]:
    """Embed a single document chunk.

    Args:
        text: Document text to embed.

    Returns:
        768-dimensional embedding vector.

    Raises:
        ValueError: If text is empty.
        RuntimeError: If embedding API fails after retries.
    """
```

### Inline Step Comments
Multi-step functions use numbered inline comments to document the algorithm:
```python
# ── 1. Embed query ──────────────────────────────────────────────────────
# ── 2. Hybrid search (semantic + BM25 + RRF) ────────────────────────────
# ── 3. Rerank ────────────────────────────────────────────────────────────
```

---

## Error Handling Patterns

### Validate-Early Pattern
Input validation at the top of public functions before any expensive operations:
```python
if not text or not text.strip():
    raise ValueError("embed_text: text must not be empty")
```

### Exponential Backoff Retry
External API calls use retry loops with exponential backoff:
```python
for attempt in range(1, _MAX_RETRIES + 1):
    try:
        ...
    except Exception as exc:
        last_exc = exc
        backoff = _INITIAL_BACKOFF_S * (2 ** (attempt - 1))
        logger.warning("embedding_retry", attempt=attempt, backoff_s=backoff, error=str(exc))
        if attempt < _MAX_RETRIES:
            time.sleep(backoff)
raise RuntimeError(f"...failed after {_MAX_RETRIES} attempts: {last_exc}") from last_exc
```

### Graceful Degradation
Network-dependent functions return empty lists rather than raising exceptions, to avoid crashing the SSE stream:
```python
except Exception as exc:
    logger.error("semantic_search_failed", error=str(exc))
    return []   # return empty rather than crashing the SSE stream
```

### Exception Chaining
Always use `raise ... from exc` to preserve the original traceback.

### Skip-and-Continue for Partial Failures
In loops over external data (e.g. PDF pages), catch exceptions per-item and continue:
```python
try:
    raw = page.extract_text() or ""
except Exception:
    continue  # Skip pages that fail extraction (scanned images, etc.)
```

---

## Logging Patterns

### Logger Instantiation
Every module creates its logger at module level using `__name__`:
```python
logger = structlog.get_logger(__name__)
```

### Structured Event Logging
All log calls use keyword arguments (structlog key=value style), never f-strings in the event name:
```python
logger.info("embed_batch_complete", total_texts=len(texts), total_vectors=len(all_vectors))
logger.warning("embedding_retry", attempt=attempt, backoff_s=backoff, error=str(exc))
logger.error("generator_stream_error", error=str(exc), error_type=type(exc).__name__)
```

### Log Event Naming
Event names are `snake_case` verb-noun strings describing what happened:
- `"embedding_retry"`, `"embedding_failed"`, `"embed_batch_complete"`
- `"qdrant_collection_created"`, `"qdrant_upsert_batch"`, `"qdrant_reconnecting"`
- `"bm25_index_built"`, `"bm25_rebuilding"`, `"bm25_no_index"`
- `"hybrid_search"`, `"reranker_top3"`, `"query_processed"`, `"document_uploaded"`

### Progress Logging in Loops
Batch operations log progress at each iteration:
```python
logger.info("embed_batch_progress", batch=batch_idx + 1, total_batches=total_batches, batch_size=len(batch))
```

---

## Semantic / Architectural Patterns

### Hybrid Search Architecture
The retrieval pipeline always runs two independent retrievers and fuses results:
1. Qdrant semantic search (cosine similarity, dense vectors)
2. BM25Okapi keyword search (in-memory, per-document)
3. Reciprocal Rank Fusion with `K=60`: `rrf_score += 1 / (60 + rank)`

### Score Normalisation
BM25 raw scores are always min-max normalised to [0,1] before fusion or weighting. Semantic scores from Qdrant cosine similarity are already in [0,1].

### Adaptive Weighting
The reranker uses different weight profiles based on query length:
- Short queries (< 3 words): higher BM25 weight (0.45) — better for exact term matching
- Normal queries (≥ 3 words): higher semantic weight (0.55) — better for paraphrase

### SSE Event Protocol
The `/ask` endpoint streams events in a strict order:
1. `{"type": "sources", "chunks": [...]}` — sent first so client can show citations
2. `{"type": "token", "content": "..."}` — one per LLM token
3. `{"type": "done", "latency_ms": N}` — signals end of stream

Logging of query metrics happens after the `done` event.

### Fallback Chain in Generator
`stream_answer()` has a two-level fallback:
1. Try streaming generation
2. On failure, fall back to non-streaming `generate_content`
3. On second failure, yield a user-friendly error message

### BM25 Lazy Rebuild
If the in-memory BM25 index is missing (e.g. after container restart), `bm25_search()` automatically calls `_rebuild_bm25_from_qdrant()` to reconstruct it from stored payloads before searching.

### Gemma Model Detection
The generator detects Gemma models at module load time and adjusts prompt construction accordingly (system instruction prepended to prompt body instead of using `GenerateContentConfig.system_instruction`):
```python
_IS_GEMMA = _settings.gemini_generation_model.startswith("gemma")
```

### In-Memory Registry with Qdrant Fallback
`document_registry` (dict) serves as a fast in-memory cache for document listings. On container restart, `get_all_documents()` falls back to scrolling Qdrant and repopulates the registry.

---

## FastAPI Conventions

### Lifespan for Startup/Shutdown
Use `@asynccontextmanager` lifespan instead of deprecated `on_event` handlers:
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    init_qdrant_collection()
    yield
    logger.info("finsight_shutdown")
```

### Endpoint Tags
All endpoints are tagged for OpenAPI grouping: `tags=["System"]`, `tags=["Documents"]`, `tags=["Query"]`.

### Inline Request Schemas
Simple request bodies are defined as inline Pydantic models in `main.py` with Field validators:
```python
class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    doc_id: str = Field(..., min_length=1)
```

### SSE Response Headers
SSE endpoints always set these headers to prevent proxy buffering:
```python
headers={
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}
```

### HTTP Error Handling
Use `raise HTTPException(status_code=..., detail=str(exc))` for client errors. Catch `ValueError` from service layer and convert to 400/422 responses.

---

## Configuration Patterns

### Pydantic-Settings with Validators
Use `@field_validator` with `@classmethod` for cross-field and format validation:
```python
@field_validator("qdrant_url")
@classmethod
def validate_qdrant_url(cls, v: str) -> str:
    if not v.startswith(("https://", "http://")):
        raise ValueError("QDRANT_URL must start with https:// or http://")
    return v.rstrip("/")
```

### Singleton Settings
`get_settings()` is decorated with `@lru_cache` to ensure a single Settings instance:
```python
@lru_cache
def get_settings() -> Settings:
    return Settings()
```

---

## Deployment Conventions

### Docker
- Base image: `python:3.11-slim` (no GPU, no heavy ML)
- `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1` always set
- Dependencies installed before copying app code (layer caching)
- `PORT` env var injected by Render at runtime

### Render
- `render.yaml` blueprint defines the service declaratively
- Secrets (`GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`) are `sync: false` — set manually in dashboard
- Health check path: `/health`
- `autoDeploy: true`
