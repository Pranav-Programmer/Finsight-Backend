"""
FinSight Backend — Chunker Service

Handles two responsibilities:
1. PDF text extraction via PyPDF2
2. Token-aware document chunking via LangChain + tiktoken

All token counting uses the ``cl100k_base`` encoding (GPT-4 / ada-002
family) so chunk sizes are measured in *tokens*, not characters.
"""

from __future__ import annotations

import io
import re
from typing import Any

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

# ── Module-level tokeniser (loaded once, reused) ────────────────
_ENCODING = tiktoken.get_encoding("cl100k_base")

# ── Chunking constants ──────────────────────────────────────────
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 100
MIN_EXTRACTED_LENGTH = 50


# ─────────────────────────────────────────────────────────────────
# 1. PDF Text Extraction
# ─────────────────────────────────────────────────────────────────


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract and clean text from a PDF file provided as raw bytes.

    Processing steps:
        1. Read all pages via PyPDF2.
        2. Strip null bytes (``\\x00``) from each page.
        3. Collapse runs of whitespace (``\\s{3,}``) into double newlines.
        4. Join pages with double newlines.
        5. Final strip of leading / trailing whitespace.

    Args:
        file_bytes: Raw PDF content as bytes.

    Returns:
        Cleaned, concatenated text from all pages.

    Raises:
        ValueError: If the PDF cannot be read, contains no extractable
            text, or the extracted text is shorter than 50 characters.
    """
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise ValueError(f"Failed to read PDF: {exc}") from exc
    except Exception as exc:
        raise ValueError(
            f"Unexpected error while opening PDF: {exc}"
        ) from exc

    if len(reader.pages) == 0:
        raise ValueError("PDF contains no pages")

    page_texts: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            # Skip pages that fail extraction (scanned images, etc.)
            continue

        # Strip null bytes
        cleaned = raw.replace("\x00", "")

        # Collapse excessive whitespace (3+ whitespace chars → double newline)
        cleaned = re.sub(r"\s{3,}", "\n\n", cleaned)

        cleaned = cleaned.strip()
        if cleaned:
            page_texts.append(cleaned)

    full_text = "\n\n".join(page_texts).strip()

    if not full_text or len(full_text) < MIN_EXTRACTED_LENGTH:
        raise ValueError(
            f"Extracted text is too short ({len(full_text)} chars). "
            f"The PDF may be scanned/image-based or contain no readable text. "
            f"Minimum required: {MIN_EXTRACTED_LENGTH} characters."
        )

    return full_text


# ─────────────────────────────────────────────────────────────────
# 2. Token-aware Document Chunking
# ─────────────────────────────────────────────────────────────────


def _token_length(text: str) -> int:
    """Return the number of tokens in *text* using cl100k_base."""
    return len(_ENCODING.encode(text))


def chunk_document(
    text: str,
    doc_id: str,
    filename: str,
) -> list[dict[str, Any]]:
    """Split a document into token-measured chunks with metadata.

    Uses LangChain's ``RecursiveCharacterTextSplitter`` configured with
    a tiktoken-based length function so that ``chunk_size`` and
    ``chunk_overlap`` are counted in **tokens**, not characters.

    The splitter still operates on character boundaries (splitting on
    ``["\\n\\n", "\\n", ". ", " ", ""]``) but measures each candidate
    chunk in tokens to decide where to cut.

    Args:
        text:     Full document text (output of ``extract_text_from_pdf``).
        doc_id:   Unique identifier for the source document.
        filename: Original filename of the uploaded document.

    Returns:
        A list of chunk dicts, each containing::

            {
                "chunk_id":    "{doc_id}_chunk_{index}",
                "doc_id":      str,
                "filename":    str,
                "text":        str,
                "token_count": int,
                "chunk_index": int,
            }
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        length_function=_token_length,
        separators=["\n\n", "\n", ". ", " ", ""],
        strip_whitespace=True,
    )

    raw_chunks: list[str] = splitter.split_text(text)

    chunks: list[dict[str, Any]] = []
    for index, chunk_text in enumerate(raw_chunks):
        chunks.append(
            {
                "chunk_id": f"{doc_id}_chunk_{index}",
                "doc_id": doc_id,
                "filename": filename,
                "text": chunk_text,
                "token_count": _token_length(chunk_text),
                "chunk_index": index,
            }
        )

    return chunks
