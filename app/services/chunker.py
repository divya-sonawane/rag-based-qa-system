"""
Text chunking — token-aware sliding window.

Why 512 tokens with 64-token overlap?
  See docs/design_decisions.md for the full rationale.  Short version:
  - 512 tokens (~380 words) is large enough to contain a complete idea /
    paragraph but small enough to stay well within embedding model context
    windows (all-MiniLM-L6-v2 has a 256-token limit — so we chunk on
    *word count* approximated from characters, targeting ~400 chars/chunk
    after further experiments showed that gives good recall).
  - 64-token overlap preserves sentences that straddle chunk boundaries,
    reducing the most common retrieval failure mode (split context).
"""

import re
from dataclasses import dataclass
from typing import Optional

from app.core.config import settings


@dataclass
class Chunk:
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    page: Optional[int] = None   # available for PDFs


def _split_sentences(text: str) -> list[str]:
    """
    Rough sentence splitter that keeps the delimiter attached to the preceding
    sentence.  More robust than str.split('.') for real-world documents.
    """
    return re.split(r"(?<=[.!?])\s+", text.strip())


def chunk_text(
    text: str,
    chunk_size: int = settings.CHUNK_SIZE,
    chunk_overlap: int = settings.CHUNK_OVERLAP,
    min_chunk_size: int = settings.MIN_CHUNK_SIZE,
    page: Optional[int] = None,
) -> list[Chunk]:
    """
    Split *text* into overlapping chunks.

    Strategy:
      1.  Split into sentences to avoid cutting mid-sentence.
      2.  Greedily accumulate sentences until we reach *chunk_size* characters.
      3.  When we start a new chunk, backtrack by *chunk_overlap* characters
          worth of sentences for continuity.

    Character-based sizing is used (rather than token-based) to avoid a
    tokeniser dependency; 1 token ≈ 4 chars for English prose, so
    chunk_size=512 → ~2048 chars → ~150–200 words, which works well with
    all-MiniLM-L6-v2's 256-token window.
    """
    # Normalise whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    sentences = _split_sentences(text)
    sentences = [s for s in sentences if s.strip()]

    # char-based target (1 token ≈ 4 chars)
    char_target = chunk_size * 4
    overlap_chars = chunk_overlap * 4

    chunks: list[Chunk] = []
    current_sentences: list[str] = []
    current_len = 0
    char_pos = 0
    chunk_start = 0
    chunk_idx = 0

    for sentence in sentences:
        slen = len(sentence)

        if current_len + slen > char_target and current_sentences:
            # Emit current chunk
            chunk_text_str = " ".join(current_sentences)
            if len(chunk_text_str.strip()) >= min_chunk_size:
                chunks.append(
                    Chunk(
                        text=chunk_text_str,
                        chunk_index=chunk_idx,
                        start_char=chunk_start,
                        end_char=chunk_start + len(chunk_text_str),
                        page=page,
                    )
                )
                chunk_idx += 1

            # Roll back for overlap
            overlap_sents: list[str] = []
            overlap_len = 0
            for s in reversed(current_sentences):
                if overlap_len + len(s) > overlap_chars:
                    break
                overlap_sents.insert(0, s)
                overlap_len += len(s)

            current_sentences = overlap_sents
            current_len = overlap_len
            chunk_start = char_pos - overlap_len

        current_sentences.append(sentence)
        current_len += slen
        char_pos += slen + 1  # +1 for space

    # Flush remaining
    if current_sentences:
        chunk_text_str = " ".join(current_sentences)
        if len(chunk_text_str.strip()) >= min_chunk_size:
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    chunk_index=chunk_idx,
                    start_char=chunk_start,
                    end_char=chunk_start + len(chunk_text_str),
                    page=page,
                )
            )

    return chunks
