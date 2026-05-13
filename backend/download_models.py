"""
Download ONNX model files for Nomic text and vision models.

Run once before starting the server:
    python backend/download_models.py

Downloads into:
    models/text/   — tokenizer.json, tokenizer_config.json,
                     model_fp16.onnx, model_int8.onnx, model_q4f16.onnx
    models/vision/ — preprocessor_config.json,
                     model_fp16.onnx, model_int8.onnx, model_q4f16.onnx
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("ERROR: huggingface_hub not installed.  Run:  pip install huggingface-hub")
    sys.exit(1)

MODELS_DIR  = Path(__file__).parent.parent / "models"
TEXT_REPO   = "nomic-ai/nomic-embed-text-v1.5"
VISION_REPO = "nomic-ai/nomic-embed-vision-v1.5"

# (repo_path, local_filename)
TEXT_FILES: list[tuple[str, str]] = [
    ("tokenizer.json",         "tokenizer.json"),
    ("tokenizer_config.json",  "tokenizer_config.json"),
    ("onnx/model_fp16.onnx",   "model_fp16.onnx"),
    ("onnx/model_int8.onnx",   "model_int8.onnx"),
    ("onnx/model_q4f16.onnx",  "model_q4f16.onnx"),
]

VISION_FILES: list[tuple[str, str]] = [
    ("preprocessor_config.json", "preprocessor_config.json"),
    ("onnx/model_fp16.onnx",     "model_fp16.onnx"),
    ("onnx/model_int8.onnx",     "model_int8.onnx"),
    ("onnx/model_q4.onnx",       "model_q4f16.onnx"),   # vision repo uses model_q4.onnx
]


def download(repo_id: str, repo_filename: str, dest: Path) -> bool:
    """Download a single file from HuggingFace Hub and copy it to dest."""
    if dest.exists():
        size_mb = dest.stat().st_size / 1_048_576
        print(f"  ✓  already exists: {dest.name}  ({size_mb:.0f} MB)")
        return True

    print(f"  ↓  downloading {repo_filename} …", end="", flush=True)
    try:
        cached = hf_hub_download(repo_id=repo_id, filename=repo_filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dest)
        size_mb = dest.stat().st_size / 1_048_576
        print(f"  {size_mb:.0f} MB  ✓")
        return True
    except Exception as exc:
        print(f"\n  WARN  could not download '{repo_filename}': {exc}")
        return False


def main() -> None:
    print("=" * 60)
    print("  Nomic ONNX model downloader")
    print("=" * 60)

    text_dir   = MODELS_DIR / "text"
    vision_dir = MODELS_DIR / "vision"

    print(f"\n[Text model]  {TEXT_REPO}")
    for repo_fn, local_fn in TEXT_FILES:
        download(TEXT_REPO, repo_fn, text_dir / local_fn)

    print(f"\n[Vision model]  {VISION_REPO}")
    for repo_fn, local_fn in VISION_FILES:
        download(VISION_REPO, repo_fn, vision_dir / local_fn)

    print(f"\nAll done.  Models saved to: {MODELS_DIR.resolve()}")


if __name__ == "__main__":
    main()
