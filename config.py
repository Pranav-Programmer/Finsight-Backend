"""
FinSight Backend — Centralised Configuration

Loads all environment variables with validation via pydantic-settings.
Raises clear errors at startup if required vars are missing.
"""

from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
    env_file=Path(__file__).resolve().parent / ".env",
    env_file_encoding="utf-8",
    case_sensitive=False,
    extra="ignore",
    )

    # ── Gemini AI ────────────────────────────────────────────────
    gemini_api_key: str = Field(
        ...,
        description="Google Gemini API key (free tier)",
    )
    gemini_generation_model: str = Field(
        default="gemma-3-27b-it",
        description="Model for text generation (Gemini or Gemma via Gemini API)",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini model for text embeddings",
    )
    embedding_dimension: int = Field(
        default=768,
        description="Dimension of text-embedding-004 vectors",
    )

    # ── Qdrant Cloud ────────────────────────────────────────────
    qdrant_url: str = Field(
        ...,
        description="Qdrant Cloud cluster URL (https://…qdrant.io)",
    )
    qdrant_api_key: str = Field(
        ...,
        description="Qdrant Cloud API key",
    )
    collection_name: str = Field(
        default="finsight_docs",
        description="Qdrant collection name for document vectors",
    )

    # ── Chunking ────────────────────────────────────────────────
    chunk_size: int = Field(
        default=512,
        description="Target chunk size in tokens",
    )
    chunk_overlap: int = Field(
        default=64,
        description="Overlap between consecutive chunks in tokens",
    )

    # ── Retrieval ───────────────────────────────────────────────
    top_k_vector: int = Field(
        default=10,
        description="Number of results from vector (semantic) search",
    )
    top_k_bm25: int = Field(
        default=10,
        description="Number of results from BM25 (keyword) search",
    )
    top_k_final: int = Field(
        default=5,
        description="Final number of chunks passed to the generator after reranking",
    )
    vector_weight: float = Field(
        default=0.6,
        description="Weight for vector search scores in fusion (0-1)",
    )
    bm25_weight: float = Field(
        default=0.4,
        description="Weight for BM25 scores in fusion (0-1)",
    )

    # ── Server ──────────────────────────────────────────────────
    port: int = Field(
        default=8000,
        description="Port for uvicorn to listen on",
    )
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )

    # ── Validators ──────────────────────────────────────────────
    @field_validator("qdrant_url")
    @classmethod
    def validate_qdrant_url(cls, v: str) -> str:
        if not v.startswith(("https://", "http://")):
            raise ValueError("QDRANT_URL must start with https:// or http://")
        return v.rstrip("/")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {allowed}")
        return upper

    @field_validator("vector_weight", "bm25_weight")
    @classmethod
    def validate_weights(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("Weights must be between 0.0 and 1.0")
        return v


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance (singleton)."""
    return Settings()  # type: ignore[call-arg]
