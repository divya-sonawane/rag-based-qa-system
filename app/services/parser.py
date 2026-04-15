"""
Document parsers.

Supported formats:
  .txt  — plain text, returned as a single (text, page=None) pair
  .md   — Markdown; strip common markdown syntax before chunking
  .pdf  — PDF, one (text, page_number) pair per page using pypdf

Adding a new format:
  1. Add the extension to settings.SUPPORTED_EXTENSIONS
  2. Implement a parser function returning list[tuple[str, int|None]]
  3. Register it in PARSERS below
"""

import re
from pathlib import Path
from typing import Optional


def _parse_txt(path: Path) -> list[tuple[str, Optional[int]]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [(text, None)]


def _parse_md(path: Path) -> list[tuple[str, Optional[int]]]:
    """Strip Markdown syntax so embeddings focus on semantic content."""
    text = path.read_text(encoding="utf-8", errors="replace")
    # Remove code blocks
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`[^`]+`", "", text)
    # Remove headings markers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
    # Remove links, keep text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove images
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    # Remove horizontal rules and extra blank lines
    text = re.sub(r"^---+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return [(text.strip(), None)]


def _parse_pdf(path: Path) -> list[tuple[str, Optional[int]]]:
    """Extract text page-by-page from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("Install pypdf: pip install pypdf")

    reader = PdfReader(str(path))
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append((text, page_num))
    return pages


PARSERS = {
    ".txt": _parse_txt,
    ".md": _parse_md,
    ".pdf": _parse_pdf,
}


def parse_document(path: Path) -> list[tuple[str, Optional[int]]]:
    """
    Parse *path* and return a list of (text, page) tuples.
    Page is None for formats without page concept.
    Raises ValueError for unsupported extensions.
    """
    ext = path.suffix.lower()
    parser = PARSERS.get(ext)
    if parser is None:
        raise ValueError(
            f"Unsupported file format: '{ext}'. "
            f"Supported: {', '.join(PARSERS.keys())}"
        )
    return parser(path)
