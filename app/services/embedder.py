"""
Embedding service.

Uses sentence-transformers (all-MiniLM-L6-v2) running locally — no API key,
no latency from external calls, free.  The model is ~22MB and loads in ~1s.

Why all-MiniLM-L6-v2?
  - 384-dim embeddings are compact yet highly competitive on MTEB benchmarks
    for retrieval tasks.
  - Inference is fast on CPU (~10ms per batch of 32 sentences).
  - 256-token context window aligns well with our 512-char chunks (~130 tokens).

For production, swap out for a larger model (e.g. all-mpnet-base-v2, 768-dim)
or an API-based embedder (OpenAI, Cohere) by changing EMBEDDING_MODEL in config.
"""

from functools import lru_cache
import numpy as np

from app.core.config import settings


@lru_cache(maxsize=1)
def _get_model():
    """Lazy-load the embedding model (cached after first call)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return model


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """
    Encode a list of strings into a float32 numpy array of shape (N, dim).
    Batching avoids OOM on large document ingestion.
    """
    model = _get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,   # we normalise in the vector store
    )
    return embeddings.astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """Embed a single query string."""
    return embed_texts([text])[0]
