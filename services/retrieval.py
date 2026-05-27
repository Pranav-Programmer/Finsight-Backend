"""
FinSight Backend — Retrieval Service

Hybrid retrieval combining:
    A. **Qdrant Cloud** semantic (vector) search
    B. **BM25Okapi** keyword search (in-memory, per-document)
    C. **Reciprocal Rank Fusion (RRF)** to merge both result lists

The Qdrant client connects to a *cloud-hosted* cluster — never localhost.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any
import time

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from rank_bm25 import BM25Okapi

from config import get_settings

logger = structlog.get_logger(__name__)

# ── Module-level state ──────────────────────────────────────────
_settings = get_settings()

_qdrant: QdrantClient = QdrantClient(
    url=_settings.qdrant_url,
    api_key=_settings.qdrant_api_key,
    timeout=30,
)

def _get_qdrant() -> QdrantClient:
    """Return the Qdrant client, recreating it if the connection was lost."""
    global _qdrant
    try:
        # Quick ping to check if connection is alive
        _qdrant.get_collections()
        return _qdrant
    except Exception:
        logger.warning("qdrant_reconnecting")
        _qdrant = QdrantClient(
            url=_settings.qdrant_url,
            api_key=_settings.qdrant_api_key,
            timeout=30,
        )
        return _qdrant

# BM25 in-memory indexes keyed by doc_id
# Each value: (BM25Okapi instance, list of chunk dicts)
bm25_indexes: dict[str, tuple[BM25Okapi, list[dict[str, Any]]]] = {}


# In-memory document registry — populated on upload, cleared on delete
# doc_id → filename  (lost on container restart, same as BM25 indexes)
document_registry: dict[str, str] = {}

# ── Constants ───────────────────────────────────────────────────
_UPSERT_BATCH_SIZE = 50
_RRF_K = 60  # RRF damping constant
_WORD_RE = re.compile(r"[a-z0-9]+")  # simple tokeniser pattern


# ═════════════════════════════════════════════════════════════════
# PART A — Qdrant Cloud
# ═════════════════════════════════════════════════════════════════


def _chunk_id_to_point_id(chunk_id: str) -> int:
    """Deterministic int ID from a chunk_id string.

    Qdrant requires an integer or UUID point ID.  We hash the string
    and clamp to 18 digits to avoid overflow.
    """
    return abs(hash(chunk_id)) % (10**18)


# ─────────────────────────────────────────────────────────────────
# 1. Collection management
# ─────────────────────────────────────────────────────────────────


def init_qdrant_collection() -> None:
    """Create the Qdrant collection if it does not already exist.

    * Vector size: **768** (text-embedding-004)
    * Distance metric: **Cosine**
    * Payload fields: chunk_id, doc_id, filename, text, chunk_index,
      token_count
    """
    collection_name = _settings.collection_name

    existing = [c.name for c in _qdrant.get_collections().collections]
    if collection_name in existing:
        logger.info("qdrant_collection_exists", collection=collection_name)
        return

    _qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=_settings.embedding_dimension,  # 768
            distance=qmodels.Distance.COSINE,
        ),
    )

    # Create payload indexes for filtered search / scrolling
    for field, schema in [
        ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
        ("chunk_id", qmodels.PayloadSchemaType.KEYWORD),
        ("filename", qmodels.PayloadSchemaType.KEYWORD),
        ("chunk_index", qmodels.PayloadSchemaType.INTEGER),
    ]:
        _qdrant.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=schema,
        )

    logger.info(
        "qdrant_collection_created",
        collection=collection_name,
        vector_size=_settings.embedding_dimension,
        distance="Cosine",
    )


# ─────────────────────────────────────────────────────────────────
# 2. Upsert
# ─────────────────────────────────────────────────────────────────


def upsert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """Batch-upsert chunk vectors + payloads into Qdrant Cloud.

    Sends batches of 50 points at a time to stay friendly with the
    cloud free-tier throughput limits.

    Args:
        chunks:     List of chunk dicts from ``chunker.chunk_document``.
        embeddings: Corresponding 768-dim vectors from ``embedding.embed_batch``.

    Returns:
        Total number of points upserted.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
            f"must have the same length"
        )

    collection_name = _settings.collection_name
    total = len(chunks)
    upserted = 0

    for start in range(0, total, _UPSERT_BATCH_SIZE):
        end = min(start + _UPSERT_BATCH_SIZE, total)
        batch_chunks = chunks[start:end]
        batch_vectors = embeddings[start:end]

        points = [
            qmodels.PointStruct(
                id=_chunk_id_to_point_id(chunk["chunk_id"]),
                vector=vector,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "filename": chunk["filename"],
                    "text": chunk["text"],
                    "chunk_index": chunk["chunk_index"],
                    "token_count": chunk["token_count"],
                },
            )
            for chunk, vector in zip(batch_chunks, batch_vectors)
        ]

        _qdrant.upsert(collection_name=collection_name, points=points)
        upserted += len(points)

        logger.info(
            "qdrant_upsert_batch",
            upserted=upserted,
            total=total,
        )

    # Register document in memory after successful upsert
    if chunks:
        document_registry[chunks[0]["doc_id"]] = chunks[0]["filename"]

    return upserted


# ─────────────────────────────────────────────────────────────────
# 3. Semantic search
# ─────────────────────────────────────────────────────────────────


def semantic_search(
    query_embedding: list[float],
    top_k: int = 20,
    doc_id: str | None = None,
) -> list[dict]:
    """Semantic vector search with automatic reconnect retry.

    Retries up to 3 times with client reconnection on network errors.
    """
    global _qdrant

    query_filter = None
    if doc_id:
        query_filter = qmodels.Filter(
            must=[qmodels.FieldCondition(
                key="doc_id",
                match=qmodels.MatchValue(value=doc_id),
            )]
        )

    last_exc: Exception | None = None

    for attempt in range(1, 4):
        try:
            results = _qdrant.query_points(
                collection_name=_settings.collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            ).points

            logger.debug("semantic_search", hits=len(results), doc_id=doc_id)
            return [
                {
                    "text": (p.payload or {}).get("text", ""),
                    "chunk_id": (p.payload or {}).get("chunk_id", ""),
                    "doc_id": (p.payload or {}).get("doc_id", ""),
                    "filename": (p.payload or {}).get("filename", ""),
                    "semantic_score": p.score,
                }
                for p in results
            ]

        except Exception as exc:
            last_exc = exc
            logger.warning(
                "qdrant_semantic_search_retry",
                attempt=attempt,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            # Recreate client on DNS / connection failures
            _qdrant = QdrantClient(
                url=_settings.qdrant_url,
                api_key=_settings.qdrant_api_key,
                timeout=30,
            )
            time.sleep(attempt)   # 1s, 2s, 3s backoff

    logger.error("semantic_search_failed", error=str(last_exc), attempts=3)
    return []   # return empty rather than crashing the SSE stream


# ─────────────────────────────────────────────────────────────────
# 4. Delete document chunks
# ─────────────────────────────────────────────────────────────────


def delete_document_chunks(doc_id: str) -> None:
    """Delete all points belonging to *doc_id* from Qdrant Cloud.

    Also removes the corresponding in-memory BM25 index if present.
    """
    _qdrant.delete(
        collection_name=_settings.collection_name,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="doc_id",
                        match=qmodels.MatchValue(value=doc_id),
                    )
                ]
            )
        ),
    )

    # Clean up BM25 index
    bm25_indexes.pop(doc_id, None)
    document_registry.pop(doc_id, None)

    logger.info("deleted_document_chunks", doc_id=doc_id)


# ─────────────────────────────────────────────────────────────────
# 5. List all documents
# ─────────────────────────────────────────────────────────────────


def get_all_documents() -> list[dict[str, str]]:
    """Return all documents from the in-memory registry.

    Falls back to a Qdrant scroll if the registry is empty (e.g. after
    a server restart where documents were uploaded in a previous session).

    Returns:
        List of dicts: [{doc_id, filename}]
    """
    # Fast path — serve from memory (populated during upload in this session)
    if document_registry:
        return [
            {"doc_id": did, "filename": fname}
            for did, fname in document_registry.items()
        ]

    # Fallback path — scroll Qdrant (only needed after container restart)
    logger.info("get_all_documents_fallback", reason="registry_empty")
    seen: dict[str, str] = {}
    offset = None

    try:
        while True:
            result, next_offset = _get_qdrant().scroll(
                collection_name=_settings.collection_name,
                limit=250,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in result:
                payload = point.payload or {}
                doc_id = payload.get("doc_id", "")
                filename = payload.get("filename", "")
                if doc_id and doc_id not in seen:
                    seen[doc_id] = filename
                    document_registry[doc_id] = filename   # repopulate registry

            if next_offset is None:
                break
            offset = next_offset

    except Exception as exc:
        logger.error("get_all_documents_scroll_failed", error=str(exc))
        # Return whatever we managed to collect before the error
        return [{"doc_id": did, "filename": fname} for did, fname in seen.items()]

    logger.info("get_all_documents", count=len(seen))
    return [{"doc_id": did, "filename": fname} for did, fname in seen.items()]


# ═════════════════════════════════════════════════════════════════
# PART B — BM25 (in-memory, per-document)
# ═════════════════════════════════════════════════════════════════


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenisation for BM25.

    Splits on non-alphanumeric boundaries and returns only tokens that
    match ``[a-z0-9]+``.
    """
    return _WORD_RE.findall(text.lower())


# ─────────────────────────────────────────────────────────────────
# 7. Build BM25 index
# ─────────────────────────────────────────────────────────────────


def build_bm25_index(doc_id: str, chunks: list[dict[str, Any]]) -> None:
    """Build an in-memory BM25Okapi index for a single document.

    The index is stored in the module-level ``bm25_indexes`` dict keyed
    by *doc_id*.

    Args:
        doc_id: Unique document identifier.
        chunks: List of chunk dicts (must contain at least ``"text"``).
    """
    if not chunks:
        logger.warning("bm25_build_empty", doc_id=doc_id)
        return

    tokenized_corpus = [_tokenize(chunk["text"]) for chunk in chunks]
    index = BM25Okapi(tokenized_corpus)
    bm25_indexes[doc_id] = (index, chunks)

    logger.info(
        "bm25_index_built",
        doc_id=doc_id,
        num_chunks=len(chunks),
    )


# ─────────────────────────────────────────────────────────────────
# 8. BM25 search
# ─────────────────────────────────────────────────────────────────


def _rebuild_bm25_from_qdrant(doc_id: str) -> None:
    """Scroll all chunks for *doc_id* from Qdrant and rebuild the BM25 index.

    Called automatically by ``bm25_search`` when the in-memory index is
    missing (e.g. after a server restart).
    """
    chunks: list[dict[str, Any]] = []
    offset = None

    try:
        while True:
            result, next_offset = _qdrant.scroll(
                collection_name=_settings.collection_name,
                scroll_filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(
                        key="doc_id",
                        match=qmodels.MatchValue(value=doc_id),
                    )]
                ),
                limit=250,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in result:
                payload = point.payload or {}
                if payload.get("text"):
                    chunks.append({
                        "chunk_id":    payload.get("chunk_id", ""),
                        "doc_id":      payload.get("doc_id", ""),
                        "filename":    payload.get("filename", ""),
                        "text":        payload["text"],
                        "token_count": payload.get("token_count", 0),
                        "chunk_index": payload.get("chunk_index", 0),
                    })
            if next_offset is None:
                break
            offset = next_offset
    except Exception as exc:
        logger.error("bm25_rebuild_failed", doc_id=doc_id, error=str(exc))
        return

    if chunks:
        # Sort by chunk_index so BM25 corpus order matches original document order
        chunks.sort(key=lambda c: c["chunk_index"])
        build_bm25_index(doc_id, chunks)


def bm25_search(
    query: str,
    doc_id: str,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Run BM25 keyword search against a single document's index.

    Args:
        query:  Raw query string.
        doc_id: Document whose BM25 index to search.
        top_k:  Max results to return.

    Returns:
        List of dicts sorted by descending BM25 score::

            {text, chunk_id, doc_id, filename, bm25_score, chunk_index}

        Returns an empty list if no BM25 index exists for *doc_id*.
    """
    if doc_id not in bm25_indexes:
        logger.info("bm25_rebuilding", doc_id=doc_id)
        _rebuild_bm25_from_qdrant(doc_id)

    if doc_id not in bm25_indexes:
        logger.warning("bm25_no_index", doc_id=doc_id)
        return []

    index, chunks = bm25_indexes[doc_id]
    tokenized_query = _tokenize(query)

    if not tokenized_query:
        return []

    scores = index.get_scores(tokenized_query)

    # Pair each chunk with its BM25 score, sort descending
    scored = sorted(
        zip(scores, chunks),
        key=lambda pair: pair[0],
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for score, chunk in scored[:top_k]:
        if score <= 0.0:
            break  # remaining scores are zero or negative — stop early
        results.append(
            {
                "text": chunk["text"],
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "filename": chunk["filename"],
                "bm25_score": float(score),
                "chunk_index": chunk["chunk_index"],
            }
        )

    logger.debug("bm25_search", hits=len(results), doc_id=doc_id)
    return results


# ═════════════════════════════════════════════════════════════════
# PART C — Reciprocal Rank Fusion (RRF)
# ═════════════════════════════════════════════════════════════════


def hybrid_search(
    query: str,
    query_embedding: list[float],
    doc_id: str | None = None,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Run hybrid retrieval: semantic + BM25, merged via RRF.

    **Reciprocal Rank Fusion** formula (per result list):

        ``rrf_score += 1 / (K + rank)``

    where ``K = 60`` and ``rank`` is 1-based.  Scores from both lists
    are summed per ``chunk_id``, then sorted descending.

    Args:
        query:           Raw query text (used by BM25).
        query_embedding: 768-dim query vector (used by Qdrant).
        doc_id:          Optional — scope both searches to one document.
        top_k:           Final number of results to return.

    Returns:
        Merged list of dicts with an ``rrf_score`` field, sorted
        descending.
    """
    # Run both retrievers
    sem_results = semantic_search(query_embedding, top_k=top_k, doc_id=doc_id)

    bm25_results: list[dict[str, Any]] = []
    if doc_id is not None:
        bm25_results = bm25_search(query, doc_id=doc_id, top_k=top_k)

    # Accumulate RRF scores keyed by chunk_id
    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_data: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(sem_results, start=1):
        cid = hit["chunk_id"]
        rrf_scores[cid] += 1.0 / (_RRF_K + rank)
        chunk_data[cid] = hit  # keep latest payload

    for rank, hit in enumerate(bm25_results, start=1):
        cid = hit["chunk_id"]
        rrf_scores[cid] += 1.0 / (_RRF_K + rank)
        if cid not in chunk_data:
            chunk_data[cid] = hit

    # Sort by fused score
    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)  # type: ignore[arg-type]

    merged: list[dict[str, Any]] = []
    for cid in sorted_ids[:top_k]:
        entry = dict(chunk_data[cid])
        # Normalise keys — drop retriever-specific score, add rrf_score
        entry.pop("semantic_score", None)
        entry.pop("bm25_score", None)
        entry["rrf_score"] = round(rrf_scores[cid], 6)
        merged.append(entry)

    logger.info(
        "hybrid_search",
        semantic_hits=len(sem_results),
        bm25_hits=len(bm25_results),
        fused_results=len(merged),
        doc_id=doc_id,
    )
    return merged

