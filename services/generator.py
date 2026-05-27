"""
FinSight Backend — Generator Service

Uses Google Gemini to generate answers from retrieved RAG context.
Provides both streaming and non-streaming generation functions.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator

from google import genai
from google.genai import types
import structlog

from config import get_settings

logger = structlog.get_logger(__name__)

_settings = get_settings()

_SYSTEM_INSTRUCTION = (
    "You are FinSight, a precise financial document analyst. Answer ONLY using "
    "the provided document context below. If the answer cannot be found in the "
    "context, respond exactly with: 'This information is not available in the "
    "uploaded document.' Never use prior knowledge or make assumptions beyond "
    "the provided text. Cite which source chunk your answer references."
)

_client = genai.Client(api_key=_settings.gemini_api_key)

# Gemma models don't support system_instruction in GenerateContentConfig —
# detect at module level so both generation functions use the same logic.
_IS_GEMMA = _settings.gemini_generation_model.startswith("gemma")


def build_rag_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    """Build the prompt string with formatted chunks and the user query.

    For Gemma models the system instruction is prepended directly into the
    prompt because they don't support the system_instruction config field.
    """
    parts = []
    for i, chunk in enumerate(chunks):
        chunk_str = (
            f"[Source {i+1}: {chunk.get('filename', 'Unknown')}, "
            f"chunk {chunk.get('chunk_index', i)}]\n{chunk.get('text', '')}\n---"
        )
        parts.append(chunk_str)

    context_str = "\n".join(parts)
    body = f"Context:\n{context_str}\n\nUser Question: {query}"

    if _IS_GEMMA:
        return f"{_SYSTEM_INSTRUCTION}\n\n{body}"
    return body


def _gen_config() -> types.GenerateContentConfig | None:
    """Return GenerateContentConfig appropriate for the active model."""
    if _IS_GEMMA:
        return None  # system_instruction already in prompt
    return types.GenerateContentConfig(system_instruction=_SYSTEM_INSTRUCTION)


async def stream_answer(query: str, chunks: list[dict[str, Any]]) -> AsyncGenerator[str, None]:
    prompt = build_rag_prompt(query, chunks)
    try:
        stream = _client.aio.models.generate_content_stream(
            model=_settings.gemini_generation_model,
            contents=prompt,
            config=_gen_config(),
        )
        async for chunk in await stream:
            if chunk.text:
                yield chunk.text
    except Exception as exc:
        logger.error("generator_stream_error", error=str(exc), error_type=type(exc).__name__)
        try:
            response = await _client.aio.models.generate_content(
                model=_settings.gemini_generation_model,
                contents=prompt,
                config=_gen_config(),
            )
            if response.text:
                yield response.text
            return
        except Exception as exc2:
            logger.error("generator_fallback_error", error=str(exc2), error_type=type(exc2).__name__)
        yield "I encountered an error processing your request. Please try again."


def generate_answer(query: str, chunks: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
    prompt = build_rag_prompt(query, chunks)
    try:
        response = _client.models.generate_content(
            model=_settings.gemini_generation_model,
            contents=prompt,
            config=_gen_config(),
        )
        usage = response.usage_metadata
        return response.text or "", {
            "input_tokens": (usage.prompt_token_count or 0) if usage else 0,
            "output_tokens": (usage.candidates_token_count or 0) if usage else 0,
        }
    except Exception as exc:
        logger.error("generator_error", error=str(exc))
        return "I encountered an error processing your request. Please try again.", {"input_tokens": 0, "output_tokens": 0}
