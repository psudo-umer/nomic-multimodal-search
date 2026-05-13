"""
FastAPI application — Multimodal PDF Retrieval PoC.

Endpoints:
  GET  /health              → system status
  POST /upload              → ingest a PDF (multipart/form-data, field: file)
  GET  /search?q=…&k=10    → query the vector index
  GET  /image/{item_id}     → serve a stored image by vector-ID
  POST /reset               → clear the index + temp files
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from chunker import chunk_pages
from embeddings import (
    available_precisions,
    embed_images,
    embed_query,
    embed_texts,
    ensure_precision_loaded,
    get_precision,
    load_models,
    models_loaded,
    PRECISIONS,
    PRECISION_SIZES_MB,
    session_status,
)
from pdf_extractor import extract_pdf
from schemas import (
    HealthResponse,
    FileIndexResult,
    ResetResponse,
    SearchResponse,
    SearchResultItem,
    StoreStats,
    UploadResponse,
)
from vector_store import VectorStore

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Global state ──────────────────────────────────────────────────────────────
TEMP_DIR = Path(__file__).parent.parent / "temp"
TEMP_DIR.mkdir(exist_ok=True)

# One independent FAISS store per precision so results are never mixed.
stores: dict[str, VectorStore] = {p: VectorStore() for p in PRECISIONS}

# (precision, vector_id) → absolute filesystem path of the image
_image_registry: dict[tuple[str, int], str] = {}


def _get_store(precision: str) -> VectorStore:
    return stores.get(precision, stores["fp16"])


# ── Startup / shutdown ────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  Nomic Multimodal PDF Search  —  loading models …")
    logger.info("=" * 60)
    load_models()
    logger.info("Models ready. Server is up.")
    yield
    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Nomic Multimodal PDF Search",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    store_stats = {
        p: StoreStats(
            vectors_total=s.total,
            text_count=s.text_count,
            image_count=s.image_count,
            sources=s.sources,
        )
        for p, s in stores.items()
    }
    return HealthResponse(
        status="ok",
        models_loaded=models_loaded(),
        current_precision=get_precision(),
        available_precisions=available_precisions(),
        session_status=session_status(),
        stores=store_stats,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_files(
    files: list[UploadFile] = File(...),
    chunk_size: int = Query(512, ge=128, le=2048),
    chunk_overlap: int = Query(64, ge=0, le=256),
    render_pages: bool = Query(False),
    precision: str = Query("fp16", pattern="^(fp16|int8|int4)$"),
):
    """
    Accept one or more files in a single request.
    Supported types:
      PDFs  (.pdf)            — text chunks + embedded images extracted and indexed
      Images (.jpg/.jpeg/.png/.webp/.bmp/.gif/.tiff) — embedded directly via vision model
    """
    from PIL import Image as PILImage

    if not files:
        raise HTTPException(status_code=400, detail="No files received.")

    # Validate all filenames up front
    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
    _PDF_EXT    = ".pdf"
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in (_IMAGE_EXTS | {_PDF_EXT}):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: '{f.filename}'. "
                       f"Accepted: PDF and {', '.join(sorted(_IMAGE_EXTS))}",
            )

    logger.info(
        "Ensuring [%s] ONNX sessions are loaded for %d file(s)…", precision, len(files)
    )
    ensure_precision_loaded(precision)

    store       = _get_store(precision)
    file_results: list[FileIndexResult] = []
    total_chunks = 0
    total_images = 0

    for upload in files:
        fname = upload.filename or "unnamed"
        ext   = Path(fname).suffix.lower()
        data  = await upload.read()

        if len(data) == 0:
            logger.warning("Skipping empty file: %s", fname)
            continue

        # ── PDF ───────────────────────────────────────────────────────────────
        if ext == _PDF_EXT:
            session_id  = uuid.uuid4().hex[:8]
            session_dir = str(TEMP_DIR / session_id)

            logger.info("Processing PDF '%s' (%d bytes) session=%s", fname, len(data), session_id)
            extraction = extract_pdf(
                pdf_bytes=data,
                filename=fname,
                output_dir=session_dir,
                render_pages=render_pages,
            )

            # Text chunks
            page_tuples = [(p.page, p.text) for p in extraction.pages]
            chunks      = chunk_pages(page_tuples, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks_indexed = 0
            if chunks:
                text_vectors   = embed_texts([c.text for c in chunks], prefix="search_document", precision=precision)
                text_metadatas = [
                    {
                        "modality":    "text",
                        "source":      fname,
                        "page":        c.page,
                        "text":        c.text,
                        "chunk_index": c.chunk_index,
                        "char_start":  c.char_start,
                        "char_end":    c.char_end,
                    }
                    for c in chunks
                ]
                store.add(text_vectors, text_metadatas)
                chunks_indexed = len(chunks)

            # Images embedded in the PDF
            imgs_indexed = 0
            if extraction.images:
                pil_imgs   = []
                valid_imgs = []
                for img_info in extraction.images:
                    try:
                        pil_imgs.append(PILImage.open(img_info.path).convert("RGB"))
                        valid_imgs.append(img_info)
                    except Exception as exc:
                        logger.warning("Could not open PDF image %s: %s", img_info.path, exc)
                if pil_imgs:
                    img_vectors   = embed_images(pil_imgs, precision=precision)
                    img_metadatas = [
                        {
                            "modality":     "image",
                            "source":       fname,
                            "page":         img.page,
                            "image_path":   img.path,
                            "image_width":  img.width,
                            "image_height": img.height,
                        }
                        for img in valid_imgs
                    ]
                    new_ids = store.add(img_vectors, img_metadatas)
                    for vid, img_info in zip(new_ids, valid_imgs):
                        _image_registry[(precision, vid)] = img_info.path
                    imgs_indexed = len(pil_imgs)

            logger.info("[%s] PDF '%s': %d chunks + %d images", precision, fname, chunks_indexed, imgs_indexed)
            file_results.append(FileIndexResult(
                filename=fname,
                file_type="pdf",
                page_count=extraction.page_count,
                chunks_indexed=chunks_indexed,
                images_indexed=imgs_indexed,
            ))
            total_chunks += chunks_indexed
            total_images += imgs_indexed

        # ── Standalone image ──────────────────────────────────────────────────
        else:
            # Save to a session temp dir so we can serve it later
            session_id  = uuid.uuid4().hex[:8]
            session_dir = TEMP_DIR / session_id
            session_dir.mkdir(parents=True, exist_ok=True)

            # Keep original extension for correct MIME type when served
            dest = session_dir / fname
            dest.write_bytes(data)

            try:
                pil_img = PILImage.open(dest).convert("RGB")
                w, h    = pil_img.size
            except Exception as exc:
                logger.warning("Could not open image '%s': %s — skipping.", fname, exc)
                dest.unlink(missing_ok=True)
                continue

            img_vec = embed_images([pil_img], precision=precision)
            new_ids = store.add(
                img_vec,
                [{
                    "modality":     "image",
                    "source":       fname,
                    "page":         1,
                    "image_path":   str(dest),
                    "image_width":  w,
                    "image_height": h,
                }],
            )
            _image_registry[(precision, new_ids[0])] = str(dest)
            logger.info("[%s] Image '%s': id=%d (%dx%d)", precision, fname, new_ids[0], w, h)
            file_results.append(FileIndexResult(
                filename=fname,
                file_type="image",
                page_count=0,
                chunks_indexed=0,
                images_indexed=1,
            ))
            total_images += 1

    if not file_results:
        raise HTTPException(status_code=400, detail="No valid files could be processed.")

    msg = (
        f"[{precision}] Indexed {len(file_results)} file(s): "
        f"{total_chunks} text chunks + {total_images} images."
    )
    logger.info(msg)
    return UploadResponse(
        files=file_results,
        total_chunks=total_chunks,
        total_images=total_images,
        total_vectors=store.total,
        precision=precision,
        message=msg,
    )


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, description="Search query"),
    k: int = Query(10, ge=1, le=50),
    precision: str = Query("fp16", pattern="^(fp16|int8|int4)$"),
):
    active_store = _get_store(precision)
    if active_store.total == 0:
        raise HTTPException(
            status_code=400,
            detail=f"[{precision}] Index is empty. Upload a PDF with precision={precision} first.",
        )

    query_vec = embed_query(q, precision=precision)

    # ── Fetch each modality separately so we can z-score within its own pool ──
    # Corrects for the structural scale difference between text cosine scores
    # (~0.5–0.9) and cross-modal text→image scores (~0.03–0.10). A z-score
    # measures "how exceptional is this result inside its own modality" so the
    # best image and best text chunk become directly comparable.
    has_text   = active_store.text_count  > 0
    has_images = active_store.image_count > 0

    text_pool  = active_store.search(query_vec, k=k, modality="text")  if has_text   else []
    image_pool = active_store.search(query_vec, k=k, modality="image") if has_images else []

    def _zscore_pool(pool):
        """Attach .raw_score to each result, then replace .score with z-score."""
        if not pool:
            return pool
        # Stash raw cosine similarities before we overwrite .score
        for r in pool:
            r.raw_score = r.score
        scores = [r.raw_score for r in pool]
        mu = sum(scores) / len(scores)
        if len(scores) < 2:
            variance = 0.0
        else:
            variance = sum((s - mu) ** 2 for s in scores) / len(scores)
        sigma = math.sqrt(variance) if variance > 0 else 1e-9
        for r in pool:
            r.score = (r.raw_score - mu) / sigma
        return pool

    text_pool  = _zscore_pool(text_pool)
    image_pool = _zscore_pool(image_pool)

    # Merge and take the top-k by z-score
    merged = sorted(text_pool + image_pool, key=lambda r: r.score, reverse=True)[:k]

    raw_results = merged

    logger.info(
        "[%s] Search '%s' → %d results (%d text, %d image) [z-score re-ranked]",
        precision, q, len(raw_results),
        sum(1 for r in raw_results if r.modality == "text"),
        sum(1 for r in raw_results if r.modality == "image"),
    )

    items: list[SearchResultItem] = []
    for r in raw_results:
        image_url = f"/image/{precision}/{r.id}" if r.modality == "image" else None
        items.append(
            SearchResultItem(
                id=r.id,
                modality=r.modality,
                score=round(r.score, 4),
                raw_score=round(r.raw_score, 4),
                source=r.source,
                page=r.page,
                text=r.text,
                image_url=image_url,
                image_width=r.image_width,
                image_height=r.image_height,
            )
        )

    return SearchResponse(query=q, k=k, total_results=len(items), precision=precision, results=items)


@app.get("/image/{precision}/{item_id}")
def serve_image(precision: str, item_id: int):
    path = _image_registry.get((precision, item_id))
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Image not found.")
    suffix = Path(path).suffix.lower()
    media = "image/png"
    if suffix in (".jpg", ".jpeg"):
        media = "image/jpeg"
    elif suffix == ".webp":
        media = "image/webp"
    return FileResponse(path, media_type=media)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Avoid 404 noise in logs; tiny inline SVG."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="6" fill="#2563eb"/>'
        '<circle cx="11" cy="16" r="4" fill="white"/>'
        '<circle cx="22" cy="12" r="3" fill="white" opacity="0.85"/>'
        '<circle cx="22" cy="20" r="3" fill="white" opacity="0.85"/>'
        "</svg>"
    )
    return Response(content=svg.encode(), media_type="image/svg+xml")


@app.get("/precisions", include_in_schema=True)
def list_precisions():
    """Return precision modes with session load status, sizes, and indexed vector counts."""
    status = session_status()
    return {
        "all": PRECISIONS,
        "available": available_precisions(),
        "current": get_precision(),
        "indexed": {p: stores[p].total for p in PRECISIONS},
        "sessions": status,   # {"fp16": {"text": bool, "vision": bool}, ...}
        "sizes_mb": PRECISION_SIZES_MB,  # {"fp16": {"text":261,"vision":179,"total":440}, ...}
    }


@app.post("/reset", response_model=ResetResponse)
def reset_index():
    for s in stores.values():
        s.reset()
    _image_registry.clear()

    # Remove all temp session dirs
    if TEMP_DIR.exists():
        for child in TEMP_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)

    return ResetResponse(message="Index and all temporary files have been cleared.")


# ── Static frontend ───────────────────────────────────────────────────────────
# IMPORTANT: Do NOT mount StaticFiles at "/". That shadows API routes like
# GET /image/{id} — the browser would request /image/5 and Starlette would
# look for a file "image/5" under the static directory → 404 → broken images.
_frontend_dir = Path(__file__).parent.parent / "frontend"


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = _frontend_dir / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=500, detail="Frontend index.html missing.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


if _frontend_dir.is_dir():
    app.mount(
        "/static",
        StaticFiles(directory=str(_frontend_dir)),
        name="frontend_static",
    )
