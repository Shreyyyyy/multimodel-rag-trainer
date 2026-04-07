# Multi-Modal RAG System

A **production-ready Retrieval-Augmented Generation** system supporting text, tables, and images — built with FastAPI, FAISS, and `nomic-embed-text`.

---

## Architecture Overview

```
File Upload
    │
    ▼
┌─────────────┐
│  Ingestion  │  — PDF/TXT/DOCX/CSV/XLSX/PNG/JPG extraction & classification
└─────────────┘
    │  (type: text | table | image)  (size: small | medium | large)
    ▼
┌─────────────┐
│  Chunking   │  — Strategy selected automatically by type + size
└─────────────┘
    │
    ▼
┌─────────────┐
│ Embeddings  │  — nomic-embed-text, L2-normalised, batched
└─────────────┘
    │
    ▼
┌─────────────┐
│ FAISS Index │  — IndexFlatIP + JSON metadata side-car
└─────────────┘

Query
    │
    ▼
┌────────────────────────────────────────┐
│ Retrieval Pipeline                     │
│   1. Query-intent → metadata filter    │
│   2. Hybrid: BM25 + FAISS cosine       │
│   3. Cosine re-rank                    │
│   4. Build LLM context string          │
└────────────────────────────────────────┘
```

---

## Chunking Strategy

| Doc Type | Size             | Strategy |
|----------|-----------------|----------|
| **text** | small (<500 tok) | Full doc as one chunk |
| **text** | medium (500-3000) | Sliding window 400 tok, 12% overlap |
| **text** | large (>3000)    | Hierarchical: doc summary → section summaries → content chunks |
| **table** | any             | Row → prose sentence + table summary |
| **image** | any             | OCR → text chunks + caption + chart-data if chart-like |

---

## Project Structure

```
genai-enhanced/
├── multimodal_rag/
│   ├── __init__.py
│   ├── config.py           # All settings (env-configurable)
│   ├── logger.py           # Rotating file + console logger
│   ├── models.py           # Shared dataclasses (DocumentChunk, IngestedDocument)
│   ├── ingestion.py        # File loading & type classification
│   ├── chunking.py         # All chunking strategies
│   ├── embeddings.py       # sentence-transformers / transformers wrapper
│   ├── vector_store.py     # FAISS IndexFlatIP + metadata store
│   ├── retrieval.py        # BM25 + vector hybrid + reranker
│   ├── api.py              # FastAPI app (endpoints)
│   └── main.py             # uvicorn entry point
├── samples/
│   ├── annual_report.txt
│   └── sales_data.csv
├── example_usage.py        # In-process demo (no server needed)
├── http_client_example.py  # HTTP demo against running server
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Install system dependencies

```bash
sudo apt-get install -y tesseract-ocr
```

### 2. Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the end-to-end demo (no server required)

```bash
python example_usage.py
```

### 5. Start the API server

```bash
python -m multimodal_rag.main
# Server at http://localhost:8000
# Swagger UI at http://localhost:8000/docs
```

### 6. Test via HTTP (separate terminal)

```bash
python http_client_example.py
```

---

## API Reference

### `POST /ingest`
Upload a document for indexing.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@samples/annual_report.txt"
```

**Response:**
```json
{
  "doc_id": "uuid",
  "source": "annual_report.txt",
  "classified_type": "text",
  "classified_size": "large",
  "num_chunks": 18,
  "token_count": 3412,
  "processing_time_s": 4.231,
  "chunk_summary": [
    {"chunk_type": "content", "count": 15},
    {"chunk_type": "summary", "count": 1},
    {"chunk_type": "section_summary", "count": 2}
  ]
}
```

### `POST /query`
Query the indexed corpus.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What was cloud revenue in FY 2023?", "k": 5}'
```

**Response includes:**
- `chunks` — retrieved `DocumentChunk` objects with scores
- `llm_context` — formatted context string ready for an LLM
- `metadata_filter` — auto-detected filter applied
- `retrieval_time_s` — latency

### `GET /documents`
List all indexed document IDs.

### `DELETE /documents/{doc_id}`
Remove a document and all its vectors.

### `GET /health`
Liveness + vector count.

---

## Configuration

All settings are in `multimodal_rag/config.py` and overridable via `.env`:

```env
EMBEDDING_MODEL=nomic-ai/nomic-embed-text-v1
EMBEDDING_DIM=768
MEDIUM_CHUNK_SIZE=400
TOP_K=5
BM25_WEIGHT=0.3
VECTOR_WEIGHT=0.7
API_PORT=8000
```

---

## Supported File Formats

| Format | Extension | Method |
|--------|-----------|--------|
| PDF | `.pdf` | pdfplumber (text + tables) |
| Word | `.docx` | python-docx |
| Text | `.txt` | direct read |
| CSV | `.csv` | pandas |
| Excel | `.xlsx/.xls` | pandas + openpyxl |
| Images | `.png/.jpg/.jpeg/.tiff/.bmp` | pytesseract OCR |

---

## Retrieval Details

### Query Intent → Filter Mapping

| Keywords in query | Applied filter |
|-------------------|---------------|
| revenue, profit, table, count, ratio | `type=table` |
| diagram, chart, image, figure | `type=image` |
| summarize, summary, overview | `chunk_type=summary` |
| (none) | No filter |

### Hybrid Score Formula
```
hybrid_score = 0.7 × cosine_score + 0.3 × bm25_normalised_score
```

### Re-ranking
```
rerank_score = 0.6 × cosine_rescore + 0.4 × hybrid_score
```
# multimodel-rag-trainer
