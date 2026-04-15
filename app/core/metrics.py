"""
Lightweight metrics logger.

Appends JSON-lines records to a .jsonl file for easy post-hoc analysis with
tools like pandas or DuckDB.  In production, swap this out for Prometheus /
OpenTelemetry.

Tracked events:
  - document_ingested  : doc_id, filename, num_chunks, duration_ms
  - query_answered     : query_hash, top_score, num_chunks_retrieved,
                         retrieval_ms, llm_ms, total_ms, answer_length
  - retrieval_failure  : query_hash, reason (no chunks / below threshold)
"""

import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone

from app.core.config import settings


def _write(record: dict):
    path = Path(settings.METRICS_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def log_ingestion(doc_id: str, filename: str, num_chunks: int, duration_ms: float):
    _write(
        {
            "event": "document_ingested",
            "ts": datetime.now(timezone.utc).isoformat(),
            "doc_id": doc_id,
            "filename": filename,
            "num_chunks": num_chunks,
            "duration_ms": round(duration_ms, 2),
        }
    )


def log_query(
    query: str,
    top_score: float,
    num_chunks: int,
    retrieval_ms: float,
    llm_ms: float,
    total_ms: float,
    answer_length: int,
):
    _write(
        {
            "event": "query_answered",
            "ts": datetime.now(timezone.utc).isoformat(),
            "query_hash": hashlib.sha256(query.encode()).hexdigest()[:12],
            "top_score": round(top_score, 4),
            "num_chunks_retrieved": num_chunks,
            "retrieval_ms": round(retrieval_ms, 2),
            "llm_ms": round(llm_ms, 2),
            "total_ms": round(total_ms, 2),
            "answer_length": answer_length,
        }
    )


def log_retrieval_failure(query: str, reason: str):
    _write(
        {
            "event": "retrieval_failure",
            "ts": datetime.now(timezone.utc).isoformat(),
            "query_hash": hashlib.sha256(query.encode()).hexdigest()[:12],
            "reason": reason,
        }
    )


class Timer:
    """Context manager for timing code blocks."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000

    @property
    def ms(self) -> float:
        return getattr(self, "elapsed_ms", 0.0)
