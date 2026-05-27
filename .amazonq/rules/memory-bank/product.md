# FinSight Backend — Product Overview

## Project Purpose
FinSight is a RAG (Retrieval-Augmented Generation) backend API that enables financial document Q&A. Users upload PDF financial documents, which are indexed into a vector store, and can then ask natural language questions that are answered by an LLM grounded in the document content.

## Value Proposition
- Lightweight, cost-effective RAG pipeline with no heavy ML dependencies (no PyTorch, no CUDA)
- Designed for Render free tier deployment — minimal resource footprint
- Real-time streaming answers via SSE (Server-Sent Events) for responsive UX
- Hybrid search (semantic + keyword) with reranking for high-quality retrieval

## Key Features

### Document Ingestion
- PDF upload and text extraction via PyPDF2
- Semantic chunking with configurable size (default 512 tokens) and overlap (64 tokens)
- Batch embedding via Gemini Embedding API (gemini-embedding-001, 768-dim vectors)
- Upsert to Qdrant Cloud vector store + in-memory BM25 index

### Retrieval Pipeline
- Hybrid search: dense vector search (Qdrant) + sparse BM25 keyword search
- Reciprocal Rank Fusion (RRF) to merge results with configurable weights (0.6 vector / 0.4 BM25)
- Cross-encoder reranking to select top-k final chunks (default top 5)

### Answer Generation
- SSE-streaming token-by-token responses via Gemini (gemma-3-27b-it)
- Structured event protocol: `sources` → `token` → `done`
- Graceful fallback when no relevant chunks are found

### Document Management
- List all indexed documents
- Delete documents (removes Qdrant vectors + BM25 index)

### Observability
- Structured JSON logging via structlog
- In-memory ring buffer of last 100 log events accessible via `/logs`
- Per-request timing middleware (latency_ms on every request)
- Query event logging with RRF scores, reranker scores, token counts

## Target Users
- Flutter mobile app (FinSight Android app) as the primary client
- Financial analysts and individuals who need to query their own financial PDFs

## Use Cases
- Q&A over uploaded financial reports, statements, or documents
- Extracting specific financial data points from PDFs via natural language
- Reviewing source chunks that grounded an answer (citations)

## API Endpoints
| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Liveness probe — Flutter wake-up ping |
| POST | /upload | Ingest PDF into RAG pipeline |
| GET | /documents | List all indexed documents |
| DELETE | /documents/{doc_id} | Remove document from index |
| POST | /ask | SSE-streaming RAG query |
| GET | /logs | Last 100 structured log events |

## Deployment
- Containerised via Docker (python:3.11-slim base)
- Deployed on Render free tier (Oregon region) via render.yaml blueprint
- Auto-deploy enabled; health check at /health
- Secrets (GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY) set manually in Render dashboard
