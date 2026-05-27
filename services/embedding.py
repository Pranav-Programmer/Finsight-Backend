"""
services/embedding.py
---------------------
Gemini text embedding via the google-genai SDK (v1 API).
Uses text-embedding-004 (768-dimensional vectors).

Public API
----------
embed_text(text)          → list[float]   single document embedding
embed_query(query)        → list[float]   single query embedding
embed_batch(texts)        → list[list[float]]  batch with rate-limit handling
"""

from __future__ import annotations

import time
from typing import overload

import structlog
from google import genai
from google.genai import types

from config import get_settings

# ── Module-level singletons ──────────────────────────────────────────────────
logger = structlog.get_logger(__name__)
_settings = get_settings()
_client = genai.Client(
    api_key=_settings.gemini_api_key,
    http_options=types.HttpOptions(api_version="v1"),
)

# ── Constants ────────────────────────────────────────────────────────────────
_MAX_RETRIES = 3
_INITIAL_BACKOFF_S = 1.0
_BATCH_SIZE = 5
_BATCH_SLEEP_S = 1.0
_EXPECTED_DIMENSION = 768


# ── Internal helpers ─────────────────────────────────────────────────────────

@overload
def _embed_with_retry(content: str, task_type: str) -> list[float]: ...
@overload
def _embed_with_retry(content: list[str], task_type: str) -> list[list[float]]: ...

def _embed_with_retry(
    content: str | list[str],
    task_type: str,
) -> list[float] | list[list[float]]:
    """Call Gemini embed_content with exponential backoff retry.

    Args:
        content:   Single string or list of strings to embed.
        task_type: Gemini task type string (e.g. "RETRIEVAL_DOCUMENT").

    Returns:
        A single embedding vector, or a list of vectors for batch input.

    Raises:
        RuntimeError: If all retry attempts are exhausted.
    """
    model_name = _settings.gemini_embedding_model
    last_exc: Exception | None = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = _client.models.embed_content(
                model=model_name,
                contents=content,  # type: ignore[arg-type]
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=_settings.embedding_dimension,
                ),
            )
            embeddings = response.embeddings or []
            if isinstance(content, list):
                return [list(e.values or []) for e in embeddings]
            return list(embeddings[0].values or [])

        except Exception as exc:
            last_exc = exc
            backoff = _INITIAL_BACKOFF_S * (2 ** (attempt - 1))
            logger.warning(
                "embedding_retry",
                attempt=attempt,
                max_retries=_MAX_RETRIES,
                backoff_s=backoff,
                error=str(exc),
                task_type=task_type,
            )
            if attempt < _MAX_RETRIES:
                time.sleep(backoff)

    logger.error(
        "embedding_failed",
        error=str(last_exc),
        task_type=task_type,
        attempts=_MAX_RETRIES,
    )
    raise RuntimeError(
        f"Embedding failed after {_MAX_RETRIES} attempts: {last_exc}"
    ) from last_exc


# ── Public API ───────────────────────────────────────────────────────────────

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
    if not text or not text.strip():
        raise ValueError("embed_text: text must not be empty")

    vec = _embed_with_retry(text, task_type="RETRIEVAL_DOCUMENT")
    if len(vec) != _EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {_EXPECTED_DIMENSION}-dim vector, got {len(vec)}"
        )
    return vec


def embed_query(query: str) -> list[float]:
    """Embed a user query for semantic search.

    Args:
        query: User question string.

    Returns:
        768-dimensional query embedding vector.

    Raises:
        ValueError: If query is empty.
        RuntimeError: If embedding API fails after retries.
    """
    if not query or not query.strip():
        raise ValueError("embed_query: query must not be empty")

    logger.debug("embed_query", chars=len(query))
    return _embed_with_retry(query, task_type="RETRIEVAL_QUERY")


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of document chunks with rate-limit-safe batching.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of 768-dimensional embedding vectors, one per input text.
    """
    if not texts:
        return []

    all_vectors: list[list[float]] = []
    total_batches = (len(texts) + _BATCH_SIZE - 1) // _BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * _BATCH_SIZE
        batch = texts[start:start + _BATCH_SIZE]

        logger.info(
            "embed_batch_progress",
            batch=batch_idx + 1,
            total_batches=total_batches,
            batch_size=len(batch),
        )

        vectors = _embed_with_retry(batch, task_type="RETRIEVAL_DOCUMENT")
        all_vectors.extend(vectors)

        if batch_idx < total_batches - 1:
            time.sleep(_BATCH_SLEEP_S)

    logger.info(
        "embed_batch_complete",
        total_texts=len(texts),
        total_vectors=len(all_vectors),
    )
    return all_vectors