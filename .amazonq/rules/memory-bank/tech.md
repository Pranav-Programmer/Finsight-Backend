# FinSight Backend — Technology Stack

## Runtime
- Python 3.11 (specified in Dockerfile: `python:3.11-slim`)
- No PyTorch, no CUDA, no sentence-transformers — intentionally lightweight

## Web Framework
- FastAPI 0.115.6 — async HTTP framework with automatic OpenAPI docs
- Uvicorn 0.34.0 (with standard extras) — ASGI server
- python-multipart — required for FastAPI file upload handling

## AI / ML Services
| Library | Version | Purpose |
|---------|---------|---------|
| google-genai | >=0.3.0 | Gemini API client (generation + embeddings) |
| google-ai-generativelanguage | >=0.6.15 | Low-level Gemini API proto types |

### Models Used
- Generation: `gemma-3-27b-it` (default, configurable via GEMINI_GENERATION_MODEL)
- Embeddings: `gemini-embedding-001` (768-dimensional vectors)

## Vector Store
- qdrant-client >=1.18.0 — Qdrant Cloud remote client (no local Qdrant instance)
- Collection: `finsight_docs` (configurable via COLLECTION_NAME)

## Retrieval
- rank_bm25 0.2.2 — pure Python BM25 implementation (in-memory keyword index)
- langchain-text-splitters 0.3.8 — RecursiveCharacterTextSplitter for chunking
- tiktoken 0.9.0 — tokenization for accurate chunk size estimation

## PDF Processing
- PyPDF2 3.0.1 — PDF text extraction

## Configuration & Validation
- pydantic 2.11.1 — data validation and serialisation
- pydantic-settings 2.8.1 — environment variable loading with validation
- python-dotenv 1.1.0 — .env file loading

## Logging
- structlog 25.1.0 — structured JSON logging to stdout

## HTTP Client
- httpx 0.28.1 — async HTTP client (used by qdrant-client and google-genai)

## Evaluation (eval/ directory)
- ragas — RAG evaluation framework (faithfulness, answer relevancy, context precision)
- langchain-google-genai — LangChain wrapper for Gemini (used by RAGAS)

## Deployment
- Docker (python:3.11-slim base image)
- Render.com free tier (web service, Oregon region)
- render.yaml blueprint for infrastructure-as-code deployment

## Environment Variables
| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| GEMINI_API_KEY | Yes | — | Google Gemini API key |
| QDRANT_URL | Yes | — | Qdrant Cloud cluster URL (must start with https://) |
| QDRANT_API_KEY | Yes | — | Qdrant Cloud API key |
| COLLECTION_NAME | No | finsight_docs | Qdrant collection name |
| GEMINI_GENERATION_MODEL | No | gemma-3-27b-it | LLM model name |
| GEMINI_EMBEDDING_MODEL | No | gemini-embedding-001 | Embedding model name |
| EMBEDDING_DIMENSION | No | 768 | Vector dimension |
| CHUNK_SIZE | No | 512 | Target chunk size in tokens |
| CHUNK_OVERLAP | No | 64 | Overlap between chunks in tokens |
| TOP_K_VECTOR | No | 10 | Vector search result count |
| TOP_K_BM25 | No | 10 | BM25 search result count |
| TOP_K_FINAL | No | 5 | Final chunks after reranking |
| VECTOR_WEIGHT | No | 0.6 | RRF weight for vector scores |
| BM25_WEIGHT | No | 0.4 | RRF weight for BM25 scores |
| PORT | No | 8000 | Uvicorn listen port |
| LOG_LEVEL | No | INFO | Logging level |

## Development Commands

### Local Setup
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Copy and fill in environment variables
copy .env.example .env
```

### Run Locally
```bash
# Development server with auto-reload
python main.py

# Or directly with uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Docker
```bash
# Build image
docker build -t finsight-backend .

# Run container
docker run -p 8000:8000 --env-file .env finsight-backend
```

### Evaluation
```bash
# Generate test set from uploaded documents
python eval/create_test_set.py

# Run RAGAS evaluation
python eval/run_eval.py
```

### API Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- OpenAPI JSON: http://localhost:8000/openapi.json
