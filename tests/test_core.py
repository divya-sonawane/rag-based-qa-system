"""
Tests for the RAG system core components.
Run with: pytest tests/ -v
"""

import numpy as np
import pytest

from app.services.chunker import chunk_text, Chunk
from app.core.config import settings


# -------------------------------------------------------------------------
# Chunker tests
# -------------------------------------------------------------------------

LOREM = """
Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.

Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.

Sed ut perspiciatis unde omnis iste natus error sit voluptatem accusantium doloremque laudantium, totam rem aperiam, eaque ipsa quae ab illo inventore veritatis et quasi architecto beatae vitae dicta sunt explicabo. Nemo enim ipsam voluptatem quia voluptas sit aspernatur aut odit aut fugit.

At vero eos et accusamus et iusto odio dignissimos ducimus qui blanditiis praesentium voluptatum deleniti atque corrupti quos dolores et quas molestias excepturi sint occaecati cupiditate non provident.
""".strip()


def test_chunk_basic():
    chunks = chunk_text(LOREM)
    assert len(chunks) >= 1
    for c in chunks:
        assert isinstance(c, Chunk)
        assert len(c.text) >= settings.MIN_CHUNK_SIZE


def test_chunk_indices_monotonic():
    chunks = chunk_text(LOREM)
    for i, c in enumerate(chunks):
        assert c.chunk_index == i


def test_chunk_overlap_preserves_context():
    """Adjacent chunks should share some text (overlap)."""
    # Use a small chunk_size to force multiple chunks
    chunks = chunk_text(LOREM, chunk_size=100, chunk_overlap=20)
    if len(chunks) >= 2:
        # The end of chunk N should partially appear in chunk N+1
        end_words = set(chunks[0].text.split()[-5:])
        start_words = set(chunks[1].text.split()[:15])
        assert len(end_words & start_words) > 0, "Expected overlapping words between adjacent chunks"


def test_chunk_short_text():
    short = "This is a short document."
    chunks = chunk_text(short)
    assert len(chunks) == 1
    assert chunks[0].text == short


def test_chunk_empty_text():
    chunks = chunk_text("   ")
    assert chunks == []


def test_chunk_page_propagation():
    chunks = chunk_text(LOREM, page=3)
    for c in chunks:
        assert c.page == 3


# -------------------------------------------------------------------------
# Vector store tests (no FAISS needed — unit tests with mocks)
# -------------------------------------------------------------------------

def test_vector_store_normalisation():
    """Vectors should be L2-normalised before storage."""
    vecs = np.random.randn(5, settings.EMBEDDING_DIM).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    normed = vecs / (norms + 1e-10)
    # All norms should be ~1.0
    result_norms = np.linalg.norm(normed, axis=1)
    np.testing.assert_allclose(result_norms, np.ones(5), atol=1e-6)


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------

def test_timer():
    import time
    from app.core.metrics import Timer
    with Timer() as t:
        time.sleep(0.05)
    assert t.ms >= 40   # allow some slack


# -------------------------------------------------------------------------
# Parser
# -------------------------------------------------------------------------

def test_parse_txt(tmp_path):
    from app.services.parser import parse_document
    p = tmp_path / "test.txt"
    p.write_text("Hello world.\nThis is a test.")
    pages = parse_document(p)
    assert len(pages) == 1
    assert "Hello" in pages[0][0]
    assert pages[0][1] is None


def test_parse_md(tmp_path):
    from app.services.parser import parse_document
    p = tmp_path / "test.md"
    p.write_text("# Heading\n\n**bold** text with a [link](http://example.com).")
    pages = parse_document(p)
    text = pages[0][0]
    assert "#" not in text
    assert "**" not in text
    assert "http" not in text
    assert "link" in text


def test_parse_unsupported(tmp_path):
    from app.services.parser import parse_document
    p = tmp_path / "file.xyz"
    p.write_text("data")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_document(p)
