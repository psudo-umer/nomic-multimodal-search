"""
In-memory FAISS vector store.

Uses IndexFlatIP (exact inner product). Since all vectors are L2-normalised,
inner product equals cosine similarity — higher = more similar.

Metadata for each vector is stored in a parallel Python list so we can return
rich results (text snippet, image path, page number, etc.) alongside scores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)

EMBED_DIM = 768


@dataclass
class VectorMetadata:
    id: int
    modality: str               # "text" | "image"
    source: str                 # original PDF filename
    page: int                   # 1-based page number
    # Text-specific
    text: Optional[str] = None
    chunk_index: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    # Image-specific
    image_path: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None


@dataclass
class SearchResult:
    id: int
    modality: str
    score: float
    source: str
    page: int
    text: Optional[str] = None
    image_path: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    raw_score: float = 0.0   # populated by caller after z-score normalisation


class VectorStore:
    """Thread-safe-ish (single-process) FAISS IndexFlatIP store."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dim)
        self._metadata: List[VectorMetadata] = []
        self._next_id: int = 0
        logger.info("VectorStore created — FAISS IndexFlatIP dim=%d", dim)

    # ── Write ─────────────────────────────────────────────────────────────────

    def add(
        self,
        vectors: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> List[int]:
        """
        Add vectors and their metadata.

        Args:
            vectors:   float32 array of shape (N, dim), L2-normalised.
            metadatas: list of N dicts with fields matching VectorMetadata.

        Returns:
            List of assigned integer IDs.
        """
        assert vectors.ndim == 2 and vectors.shape[1] == self.dim, (
            f"Expected shape (N, {self.dim}), got {vectors.shape}"
        )
        vectors = vectors.astype(np.float32)

        ids: List[int] = []
        for i, meta_dict in enumerate(metadatas):
            vid = self._next_id
            self._next_id += 1
            meta_dict["id"] = vid
            self._metadata.append(VectorMetadata(**meta_dict))
            ids.append(vid)

        self._index.add(vectors)
        logger.debug("Added %d vectors (total: %d)", len(ids), self._index.ntotal)
        return ids

    # ── Read ──────────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        modality: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Return top-k most similar items.

        Args:
            query_vector: float32 array of shape (1, dim) or (dim,), L2-normalised.
            k:            Number of results to return (after optional modality filter).
            modality:     If set, only return results of this modality ("text"|"image").

        Returns:
            List of SearchResult sorted by descending score.
        """
        if self._index.ntotal == 0:
            return []

        qv = query_vector.astype(np.float32).reshape(1, self.dim)

        # When filtering by modality we must over-fetch then filter down to k
        k_fetch = self._index.ntotal if modality else min(k, self._index.ntotal)

        scores, indices = self._index.search(qv, k_fetch)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self._metadata[idx]
            if modality and meta.modality != modality:
                continue
            results.append(
                SearchResult(
                    id=meta.id,
                    modality=meta.modality,
                    score=float(score),
                    source=meta.source,
                    page=meta.page,
                    text=meta.text,
                    image_path=meta.image_path,
                    image_width=meta.image_width,
                    image_height=meta.image_height,
                )
            )
            if len(results) == k:
                break

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ── Maintenance ───────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all vectors and metadata."""
        self._index = faiss.IndexFlatIP(self.dim)
        self._metadata = []
        self._next_id = 0
        logger.info("VectorStore reset.")

    @property
    def total(self) -> int:
        return self._index.ntotal

    @property
    def text_count(self) -> int:
        return sum(1 for m in self._metadata if m.modality == "text")

    @property
    def image_count(self) -> int:
        return sum(1 for m in self._metadata if m.modality == "image")

    @property
    def sources(self) -> List[str]:
        seen: set[str] = set()
        out: List[str] = []
        for m in self._metadata:
            if m.source not in seen:
                seen.add(m.source)
                out.append(m.source)
        return out
