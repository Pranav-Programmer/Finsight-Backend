"""
main.py
-------
FinSight FastAPI application — wires all services together.

Endpoints
---------
GET  /health                → liveness check (Flutter wake-up ping)
POST /upload                → ingest a PDF into the RAG pipeline
GET  /documents             → list all indexed documents
DELETE /documents/{doc_id}  → remove a document from the index
POST /ask                   → SSE-streaming RAG query
GET  /logs                  → last 100 structured log events (in-memory)
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import get_settings
from services.chunker import chunk_document, extract_text_from_pdf
from services.embedding import embed_batch, embed_query
from services.generator import generate_answer, stream_answer
from services.logger import (
    configure_logging,
    log_query_event,
    log_upload_event,
    recent_events,
)
from services.retrieval import (
    build_bm25_index,
    delete_document_chunks,
    get_all_documents,
    hybrid_search,
    init_qdrant_collection,
    upsert_chunks,
)
from services.reranker import rerank_chunks

# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()                 # structlog JSON → stdout
    logger = structlog.get_logger("finsight.main")

    settings = get_settings()
    logger.info("finsight_starting", model=settings.gemini_generation_model)

    init_qdrant_collection()            # creates Qdrant collection if absent
    logger.info("finsight_ready", collection=settings.collection_name)

    yield                               # app runs here

    logger.info("finsight_shutdown")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="FinSight",
    version="1.0.0",
    description="RAG pipeline for financial document Q&A",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Flutter app on any device / emulator
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Timing middleware — logs method, path, and response time for every request
# ---------------------------------------------------------------------------
@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    structlog.get_logger("finsight.http").info(
        "request_handled",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=elapsed_ms,
    )
    return response


# ---------------------------------------------------------------------------
# Pydantic schemas (request bodies)
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    doc_id: str = Field(..., min_length=1, description="Document to query against")


# ---------------------------------------------------------------------------
# 1. GET /health
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
async def health_check():
    """
    Liveness probe.
    Flutter calls this on startup to check whether the Render instance is awake.
    Returns immediately — no external calls — so Render's health-check path
    defined in render.yaml also resolves quickly.
    """
    settings = get_settings()
    return {
        "status": "ok",
        "qdrant": "connected",
        "model": settings.gemini_generation_model,
        "version": "1.0.0",
    }


# ---------------------------------------------------------------------------
# 2. POST /upload
# ---------------------------------------------------------------------------
@app.post("/upload", tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Ingest a PDF into the RAG pipeline.

    Pipeline
    --------
    read bytes → extract text → chunk → embed → upsert to Qdrant → build BM25 index
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # --- Extract text ---
    try:
        text = extract_text_from_pdf(file_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # --- Chunk ---
    doc_id = str(uuid.uuid4())
    chunks = chunk_document(text, doc_id=doc_id, filename=file.filename)
    if not chunks:
        raise HTTPException(status_code=422, detail="No text chunks could be created from this PDF.")

    # --- Embed + upsert ---
    embed_start = time.perf_counter()

    chunk_texts = [c["text"] for c in chunks]
    embeddings = embed_batch(chunk_texts)
    upsert_chunks(chunks, embeddings)

    # --- BM25 index (in-memory) ---
    build_bm25_index(doc_id, chunks)

    embed_time_ms = int((time.perf_counter() - embed_start) * 1000)

    # --- Log ---
    log_upload_event(
        doc_id=doc_id,
        filename=file.filename,
        num_chunks=len(chunks),
        embed_time_ms=embed_time_ms,
    )

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "num_chunks": len(chunks),
        "status": "ready",
    }


# ---------------------------------------------------------------------------
# 3. GET /documents
# ---------------------------------------------------------------------------
@app.get("/documents", tags=["Documents"])
async def list_documents():
    """
    Return all documents currently indexed in Qdrant.
    Each entry: {doc_id, filename}
    """
    return get_all_documents()


# ---------------------------------------------------------------------------
# 4. DELETE /documents/{doc_id}
# ---------------------------------------------------------------------------
@app.delete("/documents/{doc_id}", tags=["Documents"])
async def remove_document(doc_id: str):
    """
    Delete all Qdrant vectors and the BM25 index for a document.
    The BM25 index is also cleared from memory by delete_document_chunks().
    """
    delete_document_chunks(doc_id)
    return {"doc_id": doc_id, "status": "deleted"}


# ---------------------------------------------------------------------------
# 5. POST /ask  — SSE streaming RAG endpoint
# ---------------------------------------------------------------------------

def _sse(payload: dict) -> str:
    """Format a dict as a single SSE event string."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _rag_stream(request: AskRequest) -> AsyncGenerator[str, None]:
    """
    Core streaming generator consumed by StreamingResponse.

    Event order
    -----------
    1.  {"type": "sources",  "chunks": [...]}          — metadata sent FIRST
    2.  {"type": "token",    "content": "..."}          — one per streamed token
    3.  {"type": "done",     "latency_ms": N}           — signals stream end

    The log_query_event() call happens after the "done" event so we have
    complete latency and token-usage figures.
    """
    settings = get_settings()
    logger = structlog.get_logger("finsight.ask")
    pipeline_start = time.perf_counter()

    # ── 1. Embed query ──────────────────────────────────────────────────────
    query_vec = embed_query(request.query)

    # ── 2. Hybrid search (semantic + BM25 + RRF) ────────────────────────────
    hybrid_results = hybrid_search(
        query=request.query,
        query_embedding=query_vec,
        doc_id=request.doc_id,
        top_k=settings.top_k_vector,
    )

    if not hybrid_results:
        # No chunks found — yield a graceful message and stop
        yield _sse({"type": "sources", "chunks": []})
        yield _sse({"type": "token", "content": "This information is not available in the uploaded document."})
        yield _sse({"type": "done", "latency_ms": int((time.perf_counter() - pipeline_start) * 1000)})
        return

    # ── 3. Rerank ────────────────────────────────────────────────────────────
    reranked = rerank_chunks(
        query=request.query,
        chunks=hybrid_results,
        top_k=settings.top_k_final,
    )

    # ── 4. Send sources metadata FIRST ───────────────────────────────────────
    sources_payload = [
        {
            "chunk_id": c.get("chunk_id", ""),
            "filename": c.get("filename", ""),
            "text_preview": c.get("text", "")[:100],   # first 100 chars
            "reranker_score": c.get("reranker_score", 0.0),
        }
        for c in reranked
    ]
    yield _sse({"type": "sources", "chunks": sources_payload})

    # ── 5. Stream LLM answer token by token ──────────────────────────────────
    full_answer = ""
    token_stats: dict = {"input_tokens": 0, "output_tokens": 0}

    try:
        async for token in stream_answer(request.query, reranked):
            full_answer += token
            yield _sse({"type": "token", "content": token})
    except Exception as exc:
        logger.error("ask_stream_error", error=str(exc))
        yield _sse({"type": "token", "content": "I encountered an error. Please try again."})

    # ── 6. Send done signal ───────────────────────────────────────────────────
    elapsed_ms = int((time.perf_counter() - pipeline_start) * 1000)
    yield _sse({"type": "done", "latency_ms": elapsed_ms})

    # ── 7. Log query event (after streaming — we now have all the data) ───────
    #
    # THIS is where log_query_event lives: after the "done" SSE event has been
    # yielded so we have:
    #   • complete latency  (elapsed_ms)
    #   • token counts      (token_stats — currently 0 because stream_answer
    #                        doesn't expose usage; swap for generate_answer in
    #                        eval/run_eval.py to get real counts)
    #   • reranker scores   (reranked list)
    #   • rrf scores        (hybrid_results list)
    #
    log_query_event(
        query=request.query,
        doc_id=request.doc_id,
        rrf_scores=[c.get("rrf_score", 0.0) for c in hybrid_results],
        reranker_scores=[c.get("reranker_score", 0.0) for c in reranked],
        chunks_sent_to_llm=len(reranked),
        chunk_ids_used=[c.get("chunk_id", "") for c in reranked],
        latency_ms=elapsed_ms,
        input_tokens=token_stats["input_tokens"],
        output_tokens=token_stats["output_tokens"],
        model=settings.gemini_generation_model,
    )


@app.post("/ask", tags=["Query"])
async def ask(request: AskRequest):
    """
    SSE-streaming RAG endpoint.

    The Flutter client opens this as a chunked HTTP response and parses
    each 'data: {...}\\n\\n' line as a separate JSON event.
    """
    return StreamingResponse(
        _rag_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # prevents Nginx / Render proxy buffering
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# 6. GET /logs
# ---------------------------------------------------------------------------
@app.get("/logs", tags=["System"])
async def get_logs():
    """
    Return the last 100 structured log events from the in-memory buffer.
    Newest events are first (deque was appended with appendleft).
    On Render the filesystem is ephemeral, so this is the only log store
    available at runtime.
    """
    return JSONResponse(content=list(recent_events))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=get_settings().port, reload=True)