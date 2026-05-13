# Nomic Multimodal PDF Search

A local PoC for multimodal (text + image) retrieval from PDF files using
**nomic-embed-text-v1.5** and **nomic-embed-vision-v1.5** — both of which
share the same 768-dim embedding space, enabling unified cross-modal search
in a single FAISS index.

**No LLM. Pure retrieval. Beautiful UI.**

---

## How it works

```
PDF upload
  └─► PyMuPDF extracts text per page + embedded raster images
        ├─► Text → recursive chunker (512 chars / 64 overlap)
        │       └─► nomic-embed-text-v1.5  ("search_document: " prefix)
        └─► Images → nomic-embed-vision-v1.5
                         ↓
               Single FAISS IndexFlatIP (768-dim, in-memory)
                         ↓
              Text query → "search_query: " + nomic-embed-text-v1.5
                         ↓
               Mixed ranked results (text chunks + images)
```

---

## Setup

### 1. Install dependencies

```bash
cd /path/to/nomic
pip install -r requirements.txt
```

> **First run** will download ~600 MB of model weights from Hugging Face.
> Subsequent runs use the local cache.

### 2. Start the server

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Open the UI

Navigate to **http://localhost:8000** in your browser.

---

## Usage

1. **Upload** — drag-and-drop or click to browse a PDF.
2. **Wait** — the backend extracts, chunks, and embeds everything (shown live).
3. **Search** — type a query; get a mixed ranked grid of text chunks and images.
4. **Click images** to open a full-size lightbox viewer.
5. **Filter** by Text / Image using the tab buttons above results.
6. **Reset** (top-right) clears the index and all temp files.

---

## Configuration (query params on `/upload`)

| Param           | Default | Description                        |
|-----------------|---------|------------------------------------|
| `chunk_size`    | 512     | Max characters per text chunk      |
| `chunk_overlap` | 64      | Overlap chars between chunks       |
| `render_pages`  | false   | Also embed full-page PNG renders   |

---

## Project structure

```
nomic/
├── backend/
│   ├── main.py          FastAPI app + all routes
│   ├── embeddings.py    Nomic text + vision wrappers
│   ├── chunker.py       Recursive character splitter
│   ├── pdf_extractor.py PyMuPDF text + image extraction
│   ├── vector_store.py  FAISS in-memory index
│   └── schemas.py       Pydantic request/response models
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── temp/               Extracted images (cleared on reset)
└── requirements.txt
```

---

## Key design decisions

- **Shared vector space**: `nomic-embed-vision-v1.5` is locked-text-aligned
  to `nomic-embed-text-v1.5`. Both produce L2-normalised 768-dim vectors so
  inner product == cosine similarity in a single unified FAISS index.
- **Task prefixes**: text documents are prefixed with `search_document:`,
  queries with `search_query:` (required by nomic-embed-text).
- **No LLM**: the pipeline is purely embed → store → retrieve. Results are
  ranked by cosine similarity score, shown with the raw score per card.
- **In-memory FAISS**: data is lost on server restart by design (PoC).
  Replace `IndexFlatIP` with `IndexHNSWFlat` + a save/load step for persistence.
