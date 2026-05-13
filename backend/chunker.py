"""
Recursive character-level text splitter.

Mimics LangChain's RecursiveCharacterTextSplitter but with zero extra deps.
Splits on a priority-ordered list of separators, producing chunks of at most
`chunk_size` characters with `chunk_overlap` characters of context carry-over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class TextChunk:
    text: str
    page: int
    chunk_index: int          # sequential index within this page's chunks
    char_start: int = 0
    char_end: int = 0


# Ordered from coarsest to finest — stop as soon as pieces are small enough
_SEPARATORS = ["\n\n", "\n", "."]


def _split_by_separator(text: str, sep: str) -> List[str]:
    if sep == "":
        return list(text)
    parts = text.split(sep)
    # Re-attach the separator to keep sentence structure readable
    return [p + sep for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _recursive_split(
    text: str,
    separators: List[str],
    chunk_size: int,
) -> List[str]:
    """Split *text* recursively until every piece is ≤ chunk_size chars."""
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0]
    remaining_seps = separators[1:]

    pieces = _split_by_separator(text, sep)

    chunks: List[str] = []
    current = ""

    for piece in pieces:
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current:
                chunks.append(current)
                current = ""
            # If a single piece is too large, recurse with finer separators
            if len(piece) > chunk_size and remaining_seps:
                sub_chunks = _recursive_split(piece, remaining_seps, chunk_size)
                chunks.extend(sub_chunks[:-1])
                current = sub_chunks[-1] if sub_chunks else ""
            else:
                current = piece

    if current.strip():
        chunks.append(current)

    return chunks


def chunk_text(
    text: str,
    page: int,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[TextChunk]:
    """
    Split *text* (from one PDF page) into overlapping chunks.

    Args:
        text:          Raw page text.
        page:          1-based page number (for metadata).
        chunk_size:    Maximum characters per chunk.
        chunk_overlap: Characters of overlap between consecutive chunks.

    Returns:
        List of TextChunk dataclasses.
    """
    text = text.strip()
    if not text:
        return []

    raw_chunks = _recursive_split(text, _SEPARATORS, chunk_size)

    result: List[TextChunk] = []
    char_cursor = 0

    for idx, chunk_text_str in enumerate(raw_chunks):
        stripped = chunk_text_str.strip()
        if not stripped:
            continue

        # Find the char position in the original text
        start = text.find(stripped, max(0, char_cursor - chunk_overlap))
        end = start + len(stripped)

        result.append(
            TextChunk(
                text=stripped,
                page=page,
                chunk_index=idx,
                char_start=start,
                char_end=end,
            )
        )

        char_cursor = max(0, end - chunk_overlap)

    return result


def chunk_pages(
    pages: List[tuple[int, str]],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[TextChunk]:
    """
    Chunk multiple pages at once.

    Args:
        pages: List of (page_number, page_text) tuples.

    Returns:
        Flat list of TextChunk objects across all pages.
    """
    all_chunks: List[TextChunk] = []
    for page_num, page_text in pages:
        all_chunks.extend(
            chunk_text(page_text, page=page_num, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    return all_chunks
