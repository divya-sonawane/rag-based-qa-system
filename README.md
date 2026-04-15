# RAG Question Answering System

A production-grade **Retrieval-Augmented Generation (RAG)** API that lets you upload documents and ask natural language questions against them.

```
POST /documents/upload   →   background ingestion   →   POST /query
```

---

## Features

- **Multi-format document support**: PDF, TXT, Markdown
- **Semantic search** via FAISS (cosine similarity on sentence-transformer embeddings)
- **Background ingestion** with real-time status polling
- **LLM-powered answers** using Claude (Anthropic API)
- **Rate limiting** (sliding window, per IP)
- **Metrics logging** (latency, similarity scores, retrieval failures)
- **Full Pydantic validation** on all request/response models
- **Persistent vector store** — survives server restarts

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/yourname/rag-system.git
cd rag-system

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set your ANTHROPIC_API_KEY
```

### 3. Run

```bash
uvicorn app.main:app --reload --port 8000
```

The API is now live at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

---

## API Reference

### Health

```
GET /health/
```
Returns vector store size and system status.

---

### Upload a document

```
POST /documents/upload
Content-Type: multipart/form-data

file: <your file>
```

**Accepted formats**: `.pdf`, `.txt`, `.md`
**Max size**: 20 MB (configurable)

**Response** `202 Accepted`:
```json
{
  "doc_id": "3f8a1c2d-...",
  "filename": "report.pdf",
  "status": "pending",
  "message": "Document accepted for processing..."
}
```

---

### Check ingestion status

```
GET /documents/{doc_id}/status
```

**Status values**: `pending` → `processing` → `completed` | `failed`

```json
{
  "doc_id": "3f8a1c2d-...",
  "filename": "report.pdf",
  "status": "completed",
  "num_chunks": 47,
  "created_at": "2025-04-13T10:00:00Z",
  "completed_at": "2025-04-13T10:00:04Z"
}
```

---

### List all documents

```
GET /documents/
```

---

### Delete a document

```
DELETE /documents/{doc_id}
```

Removes the document and all its embeddings from the vector store.

---

### Ask a question

```
POST /query/
Content-Type: application/json

{
  "question": "What were the key findings of the report?",
  "doc_ids": ["3f8a1c2d-..."],   // optional — search all docs if omitted
  "top_k": 5,
  "include_sources": true
}
```

**Response**:
```json
{
  "question": "What were the key findings of the report?",
  "answer": "The report identified three key findings: ...",
  "sources": [
    {
      "doc_id": "3f8a1c2d-...",
      "filename": "report.pdf",
      "chunk_index": 12,
      "page": 4,
      "text_preview": "The analysis revealed that...",
      "similarity_score": 0.8432
    }
  ],
  "retrieval_ms": 28.4,
  "llm_ms": 1240.7,
  "total_ms": 1269.1,
  "num_chunks_used": 5
}
```

---

## Full Example (curl)

```bash
# 1. Upload a PDF
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@annual_report.pdf"

# 2. Poll until completed
curl http://localhost:8000/documents/3f8a1c2d-.../status

# 3. Ask a question
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the revenue for Q3?"}'
```

---

## Configuration

All settings are controlled via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(required)* | Your Anthropic API key |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | Model for answer generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `CHUNK_SIZE` | `512` | Target chunk size in tokens |
| `CHUNK_OVERLAP` | `64` | Overlap between adjacent chunks |
| `TOP_K_RESULTS` | `5` | Chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.25` | Minimum cosine similarity to include a chunk |
| `RATE_LIMIT_REQUESTS` | `30` | Max requests per window |
| `RATE_LIMIT_WINDOW` | `60` | Rate limit window in seconds |
| `MAX_DOCUMENT_SIZE_MB` | `20` | Max upload size |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
rag-system/
├── app/
│   ├── main.py                 # FastAPI app, middleware, lifespan
│   ├── api/
│   │   ├── documents.py        # Upload, status, list, delete endpoints
│   │   ├── query.py            # Question answering endpoint
│   │   └── health.py           # Health check
│   ├── core/
│   │   ├── config.py           # Pydantic settings
│   │   ├── vector_store.py     # FAISS wrapper with persistence
│   │   ├── rate_limiter.py     # Sliding-window rate limiter
│   │   └── metrics.py          # Latency & quality metrics logger
│   ├── models/
│   │   └── schemas.py          # Pydantic request/response models
│   └── services/
│       ├── parser.py           # PDF, TXT, MD parsers
│       ├── chunker.py          # Token-aware sliding window chunker
│       ├── embedder.py         # sentence-transformers wrapper
│       ├── ingestion.py        # Background job pipeline
│       └── rag.py              # Retrieval + generation pipeline
├── tests/
│   └── test_core.py
├── docs/
│   └── design_decisions.md     # Chunk size rationale, failure cases, metrics
├── .env.example
├── requirements.txt
└── README.md
```

---

## Design Decisions

See [`docs/design_decisions.md`](docs/design_decisions.md) for:
- Why 512-token chunks with 64-token overlap
- A real retrieval failure case (cross-chunk aggregation)
- Latency metrics tracked and observed baselines

---

## Rate Limiting

The API enforces **30 requests per 60 seconds per IP** by default.
Responses include rate limit headers:

```
X-RateLimit-Limit: 30
X-RateLimit-Remaining: 27
X-RateLimit-Window: 60
```

On limit breach, the API returns `429 Too Many Requests` with a `Retry-After` header.

---

## Metrics

Query metrics are logged to `./data/metrics.jsonl`:

```bash
# View with jq
cat data/metrics.jsonl | jq 'select(.event == "query_answered") | {total_ms, top_score}'

# Analyse with Python
python -c "
import pandas as pd
df = pd.read_json('data/metrics.jsonl', lines=True)
print(df[df.event=='query_answered'][['retrieval_ms','llm_ms','total_ms']].describe())
"
```

---

## Architecture

See `docs/architecture.png` (or the draw.io diagram in `docs/architecture.drawio`).

**Data flow**:
```
Client
  │
  ├─► POST /documents/upload
  │       │
  │       ▼
  │   File saved to disk
  │   Doc registered (in-memory)
  │   Background task enqueued
  │       │
  │       ▼ (async worker)
  │   Parser (PDF/TXT/MD)
  │       │
  │       ▼
  │   Chunker (sliding window)
  │       │
  │       ▼
  │   Embedder (sentence-transformers)
  │       │
  │       ▼
  │   FAISS Index + metadata dict
  │       │
  │       ▼
  │   Persisted to disk
  │
  └─► POST /query/
          │
          ▼
      Embed query
          │
          ▼
      FAISS similarity search
          │
          ▼
      Top-K chunks assembled into context
          │
          ▼
      Anthropic Claude API
          │
          ▼
      Answer + sources returned
```
