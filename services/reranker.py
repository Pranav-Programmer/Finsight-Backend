"""
FinSight Backend — Reranker Service

Lightweight reranker using **weighted score fusion** — pure math, no ML
model, no model downloads.

This replaces a cross-encoder reranker.  The cross-encoder approach
(sentence-transformers) would require a ~90 MB model download
inappropriate for cloud-hosted free-tier deployments.  Weighted fusion
achieves comparable results for domain-specific financial documents
where BM25 excels at matching exact financial terms (ISIN codes, ticker
symbols, section numbers) and semantic search handles paraphrase
queries.

Algorithm
---------
1. Semantic scores are already in [0, 1] (cosine similarity).
2. BM25 scores are min-max normalised to [0, 1].
3. A keyword bonus counts how many unique query words appear in each
   chunk (ratio → [0, 1]).
4. A query-length penalty shifts weight toward BM25 for very short
   queries (< 3 words), since terse queries like "revenue" are better
   served by keyword match.
5. Final score = w_sem × semantic + w_bm25 × norm_bm25 + w_kw × keyword_bonus.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# ── Default weights (≥ 3 query words) ──────────────────────────
_W_SEMANTIC = 0.55
_W_BM25 = 0.30
_W_KEYWORD = 0.15

# ── Short-query weights (< 3 query words) ──────────────────────
_W_SEMANTIC_SHORT = 0.40
_W_BM25_SHORT = 0.45
_W_KEYWORD_SHORT = 0.15

_SHORT_QUERY_THRESHOLD = 3  # words

# Tokeniser shared with keyword bonus
_WORD_RE = re.compile(r"[a-z0-9]+")

# Numerical stability constant for min-max normalisation
_EPS = 1e-10


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation."""
    return _WORD_RE.findall(text.lower())


def _min_max_normalize(scores: list[float]) -> list[float]:
    """Normalise a list of scores to [0, 1] via min-max scaling.

    Returns all zeros if every input score is identical (avoids
    division by zero).
    """
    if not scores:
        return []

    lo = min(scores)
    hi = max(scores)
    denom = hi - lo + _EPS

    if hi - lo < _EPS:
        # All scores identical — return uniform zeros
        return [0.0] * len(scores)

    return [(s - lo) / denom for s in scores]


def _keyword_bonus(query_tokens: set[str], chunk_text: str) -> float:
    """Fraction of unique query words found in *chunk_text*.

    Returns a value in [0, 1].  If the query is empty, returns 0.
    """
    if not query_tokens:
        return 0.0

    chunk_tokens = set(_tokenize(chunk_text))
    overlap = query_tokens & chunk_tokens
    return len(overlap) / len(query_tokens)


# ─────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Rerank retrieved chunks using weighted score fusion.

    Args:
        query:  The user's raw question.
        chunks: Results from ``hybrid_search`` — each dict should
                contain at least ``text`` and optionally
                ``semantic_score``, ``bm25_score``, ``rrf_score``.
        top_k:  Number of top chunks to return.

    Returns:
        The *top_k* chunks sorted by descending ``reranker_score``,
        with the new score field appended to each dict.
    """
    if not chunks:
        return []

    # ── Tokenise query & pick weight profile ────────────────────
    query_tokens = set(_tokenize(query))
    query_word_count = len(query_tokens)

    if query_word_count < _SHORT_QUERY_THRESHOLD:
        w_sem, w_bm25, w_kw = _W_SEMANTIC_SHORT, _W_BM25_SHORT, _W_KEYWORD_SHORT
        logger.debug(
            "reranker_short_query",
            query_words=query_word_count,
            weights={"semantic": w_sem, "bm25": w_bm25, "keyword": w_kw},
        )
    else:
        w_sem, w_bm25, w_kw = _W_SEMANTIC, _W_BM25, _W_KEYWORD

    # ── 1. Semantic scores (already [0, 1] from cosine) ─────────
    raw_semantic = [
        float(c.get("semantic_score", 0.0)) for c in chunks
    ]

    # ── 2. BM25 scores — min-max normalise ──────────────────────
    raw_bm25 = [
        float(c.get("bm25_score", 0.0)) for c in chunks
    ]
    norm_bm25 = _min_max_normalize(raw_bm25)

    # ── 3. Keyword bonus ────────────────────────────────────────
    kw_bonuses = [
        _keyword_bonus(query_tokens, c.get("text", "")) for c in chunks
    ]

    # ── 4. Weighted fusion ──────────────────────────────────────
    scored: list[tuple[float, dict[str, Any]]] = []
    for i, chunk in enumerate(chunks):
        final = (
            w_sem * raw_semantic[i]
            + w_bm25 * norm_bm25[i]
            + w_kw * kw_bonuses[i]
        )
        entry = dict(chunk)  # shallow copy — don't mutate originals
        entry["reranker_score"] = round(final, 6)
        scored.append((final, entry))

    # ── 5. Sort descending, take top_k ──────────────────────────
    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [entry for _, entry in scored[:top_k]]

    # ── Log top 3 ───────────────────────────────────────────────
    top3_log = [
        {
            "chunk_id": r.get("chunk_id", "?"),
            "reranker_score": r["reranker_score"],
            "semantic": round(raw_semantic[chunks.index(
                next(c for c in chunks if c.get("chunk_id") == r.get("chunk_id"))
            )], 4) if r.get("chunk_id") else 0.0,
        }
        for r in results[:3]
    ]
    logger.info(
        "reranker_top3",
        query_words=query_word_count,
        weights={"semantic": w_sem, "bm25": w_bm25, "keyword": w_kw},
        top3=top3_log,
    )

    return results
