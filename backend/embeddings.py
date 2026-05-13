"""
Nomic embedding engine — ONNX Runtime edition, lazy-loading variant.

Supports three quantisation levels:
  fp16  → model_fp16.onnx   (highest quality)
  int8  → model_int8.onnx   (balanced)
  int4  → model_q4f16.onnx  (smallest / fastest)

Each precision uses TWO ONNX sessions (text + vision). Sessions are loaded
ON DEMAND the first time that precision is requested — not all at startup.

Text model:   nomic-embed-text-v1.5  (BERT-style WordPiece, 768-dim)
Vision model: nomic-embed-vision-v1.5 (ViT-style, 768-dim, shared vector space)

All output vectors are L2-normalised float32 → inner product == cosine similarity.

Public API:
    load_models()                              → initialise tokenizer + preprocessor only
    ensure_precision_loaded(p)                 → lazy-load text+vision for precision p
    session_status() -> dict                   → which sessions are currently in RAM
    set_precision(p)
    get_precision() -> str
    available_precisions() -> list[str]
    models_loaded() -> bool
    embed_texts(texts, prefix, precision)      → np.ndarray (N, 768)
    embed_query(query, precision)              → np.ndarray (1, 768)
    embed_images(images, precision)            → np.ndarray (N, 768)
    embed_image_file(path, precision)          → np.ndarray (1, 768)

Prerequisites (run once):
    python backend/download_models.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

# ── Directory layout ──────────────────────────────────────────────────────────
_MODELS_DIR = Path(__file__).parent.parent / "models"
_TEXT_DIR   = _MODELS_DIR / "text"
_VISION_DIR = _MODELS_DIR / "vision"

# Precision name → ONNX filename
PRECISION_FILES: Dict[str, str] = {
    "fp16": "model_fp16.onnx",
    "int8": "model_int8.onnx",
    "int4": "model_q4f16.onnx",
}
PRECISIONS: List[str] = list(PRECISION_FILES.keys())

# Approximate on-disk sizes in MB (text, vision) — shown in the UI
PRECISION_SIZES_MB: Dict[str, Dict[str, int]] = {
    "fp16": {"text": 261, "vision": 179, "total": 440},
    "int8": {"text": 131, "vision":  92, "total": 223},
    "int4": {"text": 106, "vision":  59, "total": 165},
}

EMBED_DIM   = 768
_MAX_LENGTH = 8192

_DEFAULT_IMG_MEAN = np.array([0.48145466, 0.4578275,  0.40821073], dtype=np.float32)
_DEFAULT_IMG_STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_DEFAULT_IMG_SIZE = 224

# ── Module-level singletons ───────────────────────────────────────────────────
# Sessions populated lazily — only when first requested.
_text_sessions:   Dict[str, ort.InferenceSession] = {}
_vision_sessions: Dict[str, ort.InferenceSession] = {}
_tokenizer:       Optional[Tokenizer] = None

_img_mean: np.ndarray = _DEFAULT_IMG_MEAN
_img_std:  np.ndarray = _DEFAULT_IMG_STD
_img_size: int        = _DEFAULT_IMG_SIZE

_current_precision: str = "fp16"
_initialised: bool = False   # True after tokenizer + preprocessor are loaded


# ── Internal helpers ──────────────────────────────────────────────────────────

def _ort_providers() -> List[str]:
    available = ort.get_available_providers()
    return (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )


def _make_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 0
    logger.info("Loading ONNX session: %s  (%.0f MB)", path.name, path.stat().st_size / 1_048_576)
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=_ort_providers())
    logger.info("  → loaded: %s", path.name)
    return sess


def _lazy_load_text(precision: str) -> ort.InferenceSession:
    """Return the text ONNX session for *precision*, loading it now if needed."""
    if precision not in _text_sessions:
        path = _TEXT_DIR / PRECISION_FILES[precision]
        if not path.exists():
            raise FileNotFoundError(
                f"Text ONNX [{precision}] not found at {path}.\n"
                "Run:  python backend/download_models.py"
            )
        logger.info("[LAZY] Loading text ONNX [%s]…", precision)
        _text_sessions[precision] = _make_session(path)
    return _text_sessions[precision]


def _lazy_load_vision(precision: str) -> ort.InferenceSession:
    """Return the vision ONNX session for *precision*, loading it now if needed."""
    if precision not in _vision_sessions:
        path = _VISION_DIR / PRECISION_FILES[precision]
        if not path.exists():
            raise FileNotFoundError(
                f"Vision ONNX [{precision}] not found at {path}.\n"
                "Run:  python backend/download_models.py"
            )
        logger.info("[LAZY] Loading vision ONNX [%s]…", precision)
        _vision_sessions[precision] = _make_session(path)
    return _vision_sessions[precision]


def _mean_pool(token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask   = attention_mask[:, :, np.newaxis].astype(np.float32)
    summed = (token_embeddings * mask).sum(axis=1)
    count  = mask.sum(axis=1).clip(min=1e-9)
    return summed / count


def _layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var  = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-9)
    return x / norms


def _preprocess_images(images: List[Image.Image]) -> np.ndarray:
    batch = []
    for img in images:
        img = img.convert("RGB").resize((_img_size, _img_size), Image.BICUBIC)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - _img_mean) / _img_std
        arr = arr.transpose(2, 0, 1)
        batch.append(arr)
    return np.stack(batch, axis=0)


def _load_preprocessor_config() -> None:
    global _img_mean, _img_std, _img_size
    cfg_path = _VISION_DIR / "preprocessor_config.json"
    if not cfg_path.exists():
        logger.info("preprocessor_config.json not found — using CLIP defaults.")
        return
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
        if "image_mean" in cfg:
            _img_mean = np.array(cfg["image_mean"], dtype=np.float32)
        if "image_std" in cfg:
            _img_std  = np.array(cfg["image_std"],  dtype=np.float32)
        if "size" in cfg:
            s = cfg["size"]
            if isinstance(s, int):
                _img_size = s
            elif isinstance(s, dict):
                _img_size = int(s.get("shortest_edge", s.get("height", _DEFAULT_IMG_SIZE)))
        logger.info(
            "Vision preprocessor: size=%d  mean=%s  std=%s",
            _img_size, _img_mean.round(4).tolist(), _img_std.round(4).tolist(),
        )
    except Exception as exc:
        logger.warning("Could not parse preprocessor_config.json: %s — using CLIP defaults.", exc)


# ── Public API ────────────────────────────────────────────────────────────────

def load_models() -> None:
    """
    Lightweight startup init — loads ONLY the tokenizer and image preprocessor
    config (a few MB total). Heavy ONNX sessions are loaded lazily on first use.
    Safe to call multiple times.
    """
    global _tokenizer, _initialised

    if _initialised:
        return

    # ── Tokenizer (text side, ~1 MB) ──────────────────────────────────────────
    tok_path = _TEXT_DIR / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(
            f"tokenizer.json not found at {tok_path}.\n"
            "Run:  python backend/download_models.py"
        )
    _tokenizer = Tokenizer.from_file(str(tok_path))
    _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    _tokenizer.enable_truncation(max_length=_MAX_LENGTH)
    logger.info("Tokenizer loaded from %s", tok_path)

    # ── Image preprocessor config (vision side, <1 KB) ────────────────────────
    _load_preprocessor_config()

    _initialised = True
    logger.info(
        "Engine initialised. ONNX sessions will load lazily on first use per precision."
    )


def ensure_precision_loaded(precision: str) -> None:
    """
    Force-load both the text AND vision ONNX sessions for *precision* right now.
    Useful for pre-warming before the first real request (e.g. at upload time).
    No-op if already loaded.
    """
    if not _initialised:
        load_models()
    _lazy_load_text(precision)
    _lazy_load_vision(precision)
    logger.info("Both ONNX sessions ready for precision '%s'.", precision)


def session_status() -> Dict[str, Dict[str, bool]]:
    """
    Return which ONNX sessions are currently loaded in RAM.

    Returns dict like:
        {
          "fp16": {"text": True,  "vision": False},
          "int8": {"text": False, "vision": False},
          "int4": {"text": True,  "vision": True },
        }
    """
    return {
        p: {
            "text":   p in _text_sessions,
            "vision": p in _vision_sessions,
        }
        for p in PRECISIONS
    }


def set_precision(precision: str) -> None:
    """Switch the module-level default precision."""
    global _current_precision
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision '{precision}'. Valid values: {PRECISIONS}")
    _current_precision = precision
    logger.info("Active precision → %s", precision)


def get_precision() -> str:
    return _current_precision


def available_precisions() -> List[str]:
    """Precisions whose ONNX files exist on disk (whether loaded or not)."""
    result = []
    for p, fname in PRECISION_FILES.items():
        if (_TEXT_DIR / fname).exists() or (_VISION_DIR / fname).exists():
            result.append(p)
    return result


def models_loaded() -> bool:
    """True once the tokenizer is ready (heavy ONNX sessions may still be lazy)."""
    return _initialised and _tokenizer is not None


# ── Embedding functions ───────────────────────────────────────────────────────

def embed_texts(
    texts: List[str],
    prefix: str = "search_document",
    precision: Optional[str] = None,
) -> np.ndarray:
    """
    Embed a list of text strings.

    Lazy-loads the text ONNX session for *precision* on first call.

    Pipeline:
      prefix → WordPiece tokenise → ONNX → mean pool → layer norm → L2 norm

    Returns float32 ndarray (N, 768).
    """
    if _tokenizer is None:
        raise RuntimeError("Call load_models() first.")

    prec    = precision or _current_precision
    session = _lazy_load_text(prec)   # ← lazy: loads only this precision's text model

    prefixed  = [f"{prefix}: {t}" for t in texts]
    encodings = _tokenizer.encode_batch(prefixed)

    input_ids      = np.array([e.ids            for e in encodings], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids)

    input_names = {inp.name for inp in session.get_inputs()}
    feed: Dict[str, np.ndarray] = {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
    }
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = token_type_ids

    output_name = session.get_outputs()[0].name
    token_embs  = session.run([output_name], feed)[0]   # (B, S, 768)

    embeddings = _mean_pool(token_embs, attention_mask)
    embeddings = _layer_norm(embeddings)
    embeddings = _l2_normalize(embeddings)
    return embeddings.astype(np.float32)


def embed_query(query: str, precision: Optional[str] = None) -> np.ndarray:
    """Embed a single search query. Returns float32 (1, 768)."""
    return embed_texts([query], prefix="search_query", precision=precision)


def embed_images(
    images: List[Image.Image],
    precision: Optional[str] = None,
) -> np.ndarray:
    """
    Embed a list of PIL images.

    Lazy-loads the vision ONNX session for *precision* on first call.

    Pipeline:
      resize → CLIP-normalise → ONNX → CLS token → L2 norm

    Returns float32 ndarray (N, 768).
    """
    prec    = precision or _current_precision
    session = _lazy_load_vision(prec)   # ← lazy: loads only this precision's vision model

    pixel_values = _preprocess_images(images)
    output_name  = session.get_outputs()[0].name
    token_embs   = session.run([output_name], {"pixel_values": pixel_values})[0]

    cls_embs = token_embs[:, 0, :]
    cls_embs = _l2_normalize(cls_embs)
    return cls_embs.astype(np.float32)


def embed_image_file(path: str, precision: Optional[str] = None) -> np.ndarray:
    """Embed a single image from a filesystem path. Returns float32 (1, 768)."""
    img = Image.open(path).convert("RGB")
    return embed_images([img], precision=precision)
