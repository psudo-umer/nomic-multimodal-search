"""
PDF extraction using PyMuPDF (fitz).

Extracts:
  - Per-page text
  - Embedded raster images (filtered by minimum dimension)
  - Optionally a full-page raster render (for charts / vector graphics)
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Minimum image dimension (width OR height) to keep; smaller = decorative icons
MIN_IMAGE_DIM = 64


@dataclass
class PageText:
    page: int        # 1-based
    text: str


@dataclass
class ExtractedImage:
    page: int        # 1-based
    path: str        # absolute path to saved PNG
    width: int
    height: int
    xref: int        # original PDF xref (for dedup)
    image_index: int # sequential index across whole PDF


@dataclass
class PDFExtractionResult:
    source_filename: str
    page_count: int
    pages: List[PageText] = field(default_factory=list)
    images: List[ExtractedImage] = field(default_factory=list)


def extract_pdf(
    pdf_bytes: bytes,
    filename: str,
    output_dir: str,
    min_image_dim: int = MIN_IMAGE_DIM,
    render_pages: bool = False,
) -> PDFExtractionResult:
    """
    Parse a PDF from raw bytes.

    Args:
        pdf_bytes:     Raw PDF file content.
        filename:      Original filename (used for metadata).
        output_dir:    Directory where extracted images are saved.
        min_image_dim: Ignore images smaller than this in any dimension.
        render_pages:  If True, also render each page as a PNG and save it.

    Returns:
        PDFExtractionResult with pages + images.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf") from e

    os.makedirs(output_dir, exist_ok=True)

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    result = PDFExtractionResult(
        source_filename=filename,
        page_count=len(doc),
    )

    seen_xrefs: set[int] = set()
    image_index = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_1based = page_num + 1

        # ── Text ────────────────────────────────────────────────────────────
        text = page.get_text("text")
        result.pages.append(PageText(page=page_1based, text=text))

        # ── Embedded raster images ───────────────────────────────────────────
        image_list = page.get_images(full=True)
        for img_info in image_list:
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                base_image = doc.extract_image(xref)
            except Exception as exc:
                logger.warning("Could not extract image xref %d on page %d: %s", xref, page_1based, exc)
                continue

            img_bytes = base_image["image"]
            width = base_image.get("width", 0)
            height = base_image.get("height", 0)

            if width < min_image_dim or height < min_image_dim:
                logger.debug(
                    "Skipping small image %dx%d (xref %d, page %d)",
                    width, height, xref, page_1based,
                )
                continue

            img_filename = f"img_{image_index:04d}_p{page_1based}.png"
            img_path = os.path.join(output_dir, img_filename)

            # Convert to PNG via Pillow for uniform format
            try:
                from PIL import Image as PILImage

                pil_img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                pil_img.save(img_path, "PNG")
            except Exception as exc:
                logger.warning("Could not save image xref %d: %s", xref, exc)
                continue

            result.images.append(
                ExtractedImage(
                    page=page_1based,
                    path=img_path,
                    width=width,
                    height=height,
                    xref=xref,
                    image_index=image_index,
                )
            )
            image_index += 1
            logger.debug("Saved image %s (%dx%d) from page %d", img_filename, width, height, page_1based)

        # ── Optional full-page render ────────────────────────────────────────
        if render_pages:
            try:
                mat = fitz.Matrix(1.5, 1.5)  # 1.5× zoom → decent resolution
                pix = page.get_pixmap(matrix=mat, alpha=False)
                render_path = os.path.join(output_dir, f"page_{page_1based:04d}_render.png")
                pix.save(render_path)
                result.images.append(
                    ExtractedImage(
                        page=page_1based,
                        path=render_path,
                        width=pix.width,
                        height=pix.height,
                        xref=-page_1based,       # negative = rendered page pseudo-xref
                        image_index=image_index,
                    )
                )
                image_index += 1
            except Exception as exc:
                logger.warning("Could not render page %d: %s", page_1based, exc)

    doc.close()

    logger.info(
        "Extracted %d pages, %d text blocks, %d images from '%s'",
        result.page_count,
        len(result.pages),
        len(result.images),
        filename,
    )
    return result
