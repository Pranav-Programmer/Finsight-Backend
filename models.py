"""
FinSight Backend — Pydantic Models

Request/response schemas for the API.
Service-layer models will be added as services are built.
"""

from pydantic import BaseModel, Field


# ── Health ──────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"


# ── Query ───────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="User question to answer from financial documents",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of source chunks to return",
    )


class SourceChunk(BaseModel):
    text: str = Field(..., description="Chunk text content")
    document: str = Field(default="", description="Source document name")
    page: int | None = Field(default=None, description="Page number (if available)")
    score: float = Field(default=0.0, description="Relevance score after reranking")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer from the LLM")
    sources: list[SourceChunk] = Field(
        default_factory=list,
        description="Retrieved source chunks used to generate the answer",
    )


# ── Document Upload ─────────────────────────────────────────────
class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str = "Document processed and indexed successfully"
