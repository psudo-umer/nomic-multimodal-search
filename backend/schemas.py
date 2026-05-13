"""Pydantic request/response schemas."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel

# Valid precision identifiers understood by the embedding engine and API
PrecisionType = Literal["fp16", "int8", "int4"]


class StoreStats(BaseModel):
    """Per-precision vector store statistics."""
    vectors_total: int
    text_count: int
    image_count: int
    sources: List[str]


class SessionLoadStatus(BaseModel):
    """Whether the text and vision ONNX sessions are in RAM for a precision."""
    text: bool
    vision: bool


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    current_precision: str
    available_precisions: List[str]
    # {"fp16": {"text": true, "vision": false}, ...}
    session_status: Dict[str, SessionLoadStatus]
    # One StoreStats entry per precision key ("fp16", "int8", "int4")
    stores: Dict[str, StoreStats]


class FileIndexResult(BaseModel):
    """Result for a single file within a multi-file upload."""
    filename: str
    file_type: str          # "pdf" | "image"
    page_count: int         # 0 for standalone images
    chunks_indexed: int
    images_indexed: int


class UploadResponse(BaseModel):
    files: List[FileIndexResult]
    total_chunks: int
    total_images: int
    total_vectors: int
    precision: str
    message: str


class SearchResultItem(BaseModel):
    id: int
    modality: str          # "text" | "image"
    score: float           # z-score (cross-modal normalised)
    raw_score: float       # original cosine similarity
    source: str
    page: int
    text: Optional[str] = None
    image_url: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None


class SearchResponse(BaseModel):
    query: str
    k: int
    total_results: int
    precision: str
    results: List[SearchResultItem]


class ResetResponse(BaseModel):
    message: str
