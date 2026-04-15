"""
Vector store — FAISS-backed with metadata persistence.

Design notes:
  - We use IndexFlatIP (inner product) on L2-normalised vectors, which is
    equivalent to cosine similarity but faster than IndexFlatL2 + manual
    normalisation at query time.
  - Metadata (chunk text, doc_id, page, etc.) lives in a parallel dict keyed
    by the integer FAISS index position.  This keeps the implementation simple
    without a separate SQL/NoSQL dependency.
  - Persistence: index is saved as a binary .faiss file; metadata is pickled
    alongside it so the server can restart without re-ingesting documents.
"""

import os
import pickle
from pathlib import Path
from functools import lru_cache
from typing import Optional

import numpy as np

from app.core.config import settings


class VectorStore:
    def __init__(self, index_path: str = settings.VECTOR_STORE_PATH):
        self.index_path = Path(index_path)
        self.meta_path = self.index_path.with_suffix(".meta")
        self._index = None          # faiss.Index
        self._metadata: dict[int, dict] = {}   # position → chunk metadata
        self._next_id: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self):
        """Load existing index from disk or create a fresh one."""
        import faiss

        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        if self.index_path.exists() and self.meta_path.exists():
            self._index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, "rb") as f:
                saved = pickle.load(f)
                self._metadata = saved["metadata"]
                self._next_id = saved["next_id"]
            print(f"[vector_store] Loaded existing index ({self._index.ntotal} vectors)")
        else:
            # IndexFlatIP works on inner products — vectors must be L2-normalised
            self._index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
            print("[vector_store] Created new FAISS index")

    def persist(self):
        """Save index and metadata to disk."""
        import faiss

        if self._index is None:
            return
        faiss.write_index(self._index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump(
                {"metadata": self._metadata, "next_id": self._next_id}, f
            )
        print(f"[vector_store] Persisted {self._index.ntotal} vectors")

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_chunks(self, embeddings: np.ndarray, metadata_list: list[dict]) -> list[int]:
        """
        Add normalised embeddings and their metadata.
        Returns the list of assigned integer IDs.
        """
        assert embeddings.shape[0] == len(metadata_list)

        # L2-normalise so IP == cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normed = embeddings / (norms + 1e-10)

        self._index.add(normed.astype(np.float32))

        ids = []
        for meta in metadata_list:
            self._metadata[self._next_id] = meta
            ids.append(self._next_id)
            self._next_id += 1

        return ids

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id. Returns count removed."""
        # FAISS FlatIP doesn't support deletion natively — we rebuild the index
        import faiss

        to_keep = {k: v for k, v in self._metadata.items() if v.get("doc_id") != doc_id}
        removed = len(self._metadata) - len(to_keep)

        if removed == 0:
            return 0

        # Rebuild
        new_index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
        new_meta: dict[int, dict] = {}
        new_id = 0

        for old_id, meta in sorted(to_keep.items()):
            # Retrieve the stored vector
            vec = np.zeros((1, settings.EMBEDDING_DIM), dtype=np.float32)
            self._index.reconstruct(old_id, vec[0])
            new_index.add(vec)
            new_meta[new_id] = meta
            new_id += 1

        self._index = new_index
        self._metadata = new_meta
        self._next_id = new_id
        return removed

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = settings.TOP_K_RESULTS,
        threshold: float = settings.SIMILARITY_THRESHOLD,
        doc_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Return top-k chunks sorted by cosine similarity descending.
        Optionally filter to specific document IDs.
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        # Normalise query
        norm = np.linalg.norm(query_embedding)
        q = (query_embedding / (norm + 1e-10)).astype(np.float32).reshape(1, -1)

        # Retrieve more candidates if filtering by doc_id
        fetch_k = min(self._index.ntotal, top_k * 4 if doc_ids else top_k)
        scores, indices = self._index.search(q, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            # cosine similarity: 1.0 = identical, 0.0 = orthogonal
            # FAISS inner product on normalised vecs is cosine similarity
            # We stored as IP so score IS the cosine similarity directly
            if score < threshold:
                continue
            meta = self._metadata.get(int(idx), {})
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue
            results.append({**meta, "score": float(score)})
            if len(results) >= top_k:
                break

        return results

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def index_size(self) -> int:
        return self._index.ntotal if self._index else 0

    def list_documents(self) -> list[str]:
        """Return unique document IDs currently in the store."""
        return list({v["doc_id"] for v in self._metadata.values() if "doc_id" in v})


_store: Optional[VectorStore] = None


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
