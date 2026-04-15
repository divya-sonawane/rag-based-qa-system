"""
Background ingestion pipeline.

Flow:
  upload endpoint  →  save file  →  enqueue job  →  worker picks up
    → parse  →  chunk  →  embed  →  store in FAISS  →  mark complete

Uses asyncio tasks (single-process) for the job queue.  For multi-worker
deployments, replace the in-memory queue with Celery + Redis or ARQ.
"""

import asyncio
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.core.vector_store import get_vector_store
from app.core.metrics import log_ingestion, Timer
from app.services.parser import parse_document
from app.services.chunker import chunk_text
from app.services.embedder import embed_texts
from app.models.schemas import DocumentStatus


# In-memory document registry: doc_id → metadata dict
_document_registry: dict[str, dict] = {}

# asyncio queue for pending jobs
_queue: asyncio.Queue = asyncio.Queue()

# Background worker task handle
_worker_task: Optional[asyncio.Task] = None


# -------------------------------------------------------------------------
# Registry helpers
# -------------------------------------------------------------------------

def register_document(filename: str) -> str:
    """Create a new document record and return its doc_id."""
    doc_id = str(uuid.uuid4())
    _document_registry[doc_id] = {
        "doc_id": doc_id,
        "filename": filename,
        "status": DocumentStatus.PENDING,
        "num_chunks": None,
        "error": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
    }
    return doc_id


def get_document(doc_id: str) -> Optional[dict]:
    return _document_registry.get(doc_id)


def list_documents() -> list[dict]:
    return list(_document_registry.values())


def _update_status(doc_id: str, status: DocumentStatus, **kwargs):
    rec = _document_registry.get(doc_id)
    if rec:
        rec["status"] = status
        rec.update(kwargs)


# -------------------------------------------------------------------------
# Core ingestion logic
# -------------------------------------------------------------------------

async def _ingest(doc_id: str, file_path: Path, filename: str):
    """Parse → chunk → embed → store.  Runs in a worker task."""
    _update_status(doc_id, DocumentStatus.PROCESSING)
    t_start = time.perf_counter()

    try:
        # 1. Parse
        pages = parse_document(file_path)

        # 2. Chunk all pages
        all_chunks = []
        for text, page_num in pages:
            chunks = chunk_text(text, page=page_num)
            all_chunks.extend(chunks)

        if not all_chunks:
            raise ValueError("Document parsed but produced zero chunks — may be empty or image-only PDF.")

        # 3. Embed (in thread pool to avoid blocking event loop)
        texts = [c.text for c in all_chunks]
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(None, embed_texts, texts)

        # 4. Store
        metadata_list = [
            {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": c.chunk_index,
                "page": c.page,
                "text": c.text,
                "text_preview": c.text[:200],
            }
            for c in all_chunks
        ]

        vs = get_vector_store()
        vs.add_chunks(embeddings, metadata_list)
        vs.persist()

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        _update_status(
            doc_id,
            DocumentStatus.COMPLETED,
            num_chunks=len(all_chunks),
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        log_ingestion(doc_id, filename, len(all_chunks), elapsed_ms)
        print(f"[ingest] ✓ {filename} → {len(all_chunks)} chunks in {elapsed_ms:.0f}ms")

    except Exception as exc:
        _update_status(doc_id, DocumentStatus.FAILED, error=str(exc))
        print(f"[ingest] ✗ {filename}: {exc}")


# -------------------------------------------------------------------------
# Worker and queue
# -------------------------------------------------------------------------

async def _worker():
    """Consume jobs from the queue one at a time."""
    while True:
        job = await _queue.get()
        try:
            await _ingest(**job)
        except Exception as e:
            print(f"[worker] Unexpected error: {e}")
        finally:
            _queue.task_done()


def start_worker():
    """Start the background worker task (call once at app startup)."""
    global _worker_task
    loop = asyncio.get_event_loop()
    _worker_task = loop.create_task(_worker())


async def enqueue_ingestion(doc_id: str, file_path: Path, filename: str):
    """Enqueue a document for background ingestion."""
    # Ensure worker is running
    global _worker_task
    if _worker_task is None or _worker_task.done():
        start_worker()

    await _queue.put({"doc_id": doc_id, "file_path": file_path, "filename": filename})
