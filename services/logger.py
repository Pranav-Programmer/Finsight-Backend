"""
services/logger.py
------------------
Structured logging for FinSight using structlog.

Strategy:
  - Primary output  : stdout as JSON (captured by Render's log streaming)
  - Secondary output: logs/query_log.jsonl  (local dev only — written only when
                      the logs/ directory already exists; silently skipped on Render
                      because Render's filesystem is ephemeral and the dir won't exist)
  - In-memory buffer: a module-level deque(maxlen=100) stores the last 100 events so
                      the GET /logs endpoint can serve them without touching disk.
"""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

# ---------------------------------------------------------------------------
# Module-level in-memory ring buffer  (exported so main.py can read it)
# ---------------------------------------------------------------------------
recent_events: deque[dict[str, Any]] = deque(maxlen=100)

# ---------------------------------------------------------------------------
# Optional file sink (local dev only)
# ---------------------------------------------------------------------------
_LOG_DIR = Path("logs")
_LOG_FILE = _LOG_DIR / "query_log.jsonl"
_file_logging_enabled: bool = False


def _try_enable_file_logging() -> None:
    """Enable file logging only if the logs/ directory already exists."""
    global _file_logging_enabled
    if _LOG_DIR.is_dir():
        _file_logging_enabled = True


# ---------------------------------------------------------------------------
# Public: configure_logging()
# ---------------------------------------------------------------------------
def configure_logging() -> None:
    """
    Configure structlog for the whole application.

    Call this ONCE at startup (inside the FastAPI lifespan).
    After this call every module that does:
        logger = structlog.get_logger(__name__)
    will automatically produce JSON lines on stdout.
    """
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,               # adds "level" key
            structlog.processors.TimeStamper(fmt="iso"),   # adds "timestamp" key
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),           # final JSON string
        ],
        wrapper_class=structlog.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    _try_enable_file_logging()

    # Log the configuration result so we can see it in Render's dashboard
    _get_logger().info(
        "logging_configured",
        file_logging=_file_logging_enabled,
        log_file=str(_LOG_FILE) if _file_logging_enabled else None,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _get_logger() -> structlog.BoundLogger:
    return structlog.get_logger("finsight.logger")


def _write_event(event: dict[str, Any]) -> None:
    """
    1. Push to in-memory buffer (always).
    2. Write to JSONL file (local dev only, if logs/ dir exists).
    """
    recent_events.appendleft(event)          # newest first → easy to slice for /logs

    if _file_logging_enabled:
        try:
            with _LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            # Never crash the request because of a logging failure
            pass


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Public: log_query_event()
# ---------------------------------------------------------------------------
def log_query_event(
    *,
    query: str,
    doc_id: str,
    rrf_scores: list[float],
    reranker_scores: list[float],
    chunks_sent_to_llm: int,
    chunk_ids_used: list[str],
    latency_ms: int,
    input_tokens: int,
    output_tokens: int,
    model: str,
) -> None:
    """
    Record a completed RAG query.

    Parameters
    ----------
    query               : The user's question.
    doc_id              : The Qdrant document ID that was queried.
    rrf_scores          : RRF scores of the hybrid-search results (top-5 slice).
    reranker_scores     : Final weighted scores after reranking (top-5 slice).
    chunks_sent_to_llm  : How many chunks were included in the LLM prompt.
    chunk_ids_used      : chunk_id strings of those chunks.
    latency_ms          : Total wall-clock time for the /ask endpoint in ms.
    input_tokens        : Tokens consumed by the Gemini prompt.
    output_tokens       : Tokens in the Gemini response.
    model               : Model string, e.g. "gemini-2.0-flash".
    """
    event: dict[str, Any] = {
        "event": "query_processed",
        "timestamp": _now_iso(),
        "query": query,
        "doc_id": doc_id,
        # Slice to max 5 so the payload stays readable
        "rrf_scores": [round(s, 6) for s in rrf_scores[:5]],
        "reranker_scores": [round(s, 6) for s in reranker_scores[:5]],
        "chunks_sent_to_llm": chunks_sent_to_llm,
        "chunk_ids_used": chunk_ids_used[:5],
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "model": model,
    }

    _get_logger().info("query_processed", **{k: v for k, v in event.items() if k != "event"})
    _write_event(event)


# ---------------------------------------------------------------------------
# Public: log_upload_event()
# ---------------------------------------------------------------------------
def log_upload_event(
    *,
    doc_id: str,
    filename: str,
    num_chunks: int,
    embed_time_ms: int,
) -> None:
    """
    Record a completed document upload + indexing operation.

    Parameters
    ----------
    doc_id        : UUID assigned to this document.
    filename      : Original PDF filename.
    num_chunks    : Number of text chunks created and indexed.
    embed_time_ms : Wall-clock time for the embedding + upsert phase in ms.
    """
    event: dict[str, Any] = {
        "event": "document_uploaded",
        "timestamp": _now_iso(),
        "doc_id": doc_id,
        "filename": filename,
        "num_chunks": num_chunks,
        "embed_time_ms": embed_time_ms,
    }

    _get_logger().info("document_uploaded", **{k: v for k, v in event.items() if k != "event"})
    _write_event(event)