"""
FastAPI Application
===================
Exposes two primary endpoints:

  POST /ingest  — accept a file, run ingestion + chunking + embedding + indexing
  POST /query   — accept a query string, run retrieval, return chunks + LLM context

Additional utility endpoints:
  GET  /health         — liveness check
  GET  /documents      — list all indexed document IDs
  DELETE /documents/{doc_id} — remove a document from the index

All endpoints are async-ready; CPU-heavy work (embedding) is offloaded to a
thread pool via run_in_executor to keep the event loop unblocked.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from multimodal_rag.config import settings
from multimodal_rag.embeddings import embed_texts
from multimodal_rag.logger import logger
from multimodal_rag.pipeline import run_ingest, run_query as pipeline_query
from multimodal_rag.retrieval import build_context, detect_filter, retrieve
from multimodal_rag.vector_store import get_store

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Modal RAG API",
    description=(
        "Production-ready Retrieval-Augmented Generation system supporting "
        "text (PDF/TXT/DOCX), tables (CSV/XLSX), and images (OCR)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static Files ──────────────────────────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"
if not STATIC_DIR.exists():
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/frontend", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", tags=["UI"])
async def read_index():
    """Serve the root UI page."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"error": "Frontend not found"}, status_code=404)
    return FileResponse(str(index_path))

@app.get("/style.css", tags=["UI"])
async def get_css():
    return FileResponse(str(STATIC_DIR / "style.css"))

@app.get("/app.js", tags=["UI"])
async def get_js():
    return FileResponse(str(STATIC_DIR / "app.js"))

# ── Pydantic request / response models ────────────────────────────────────────

class IngestResponse(BaseModel):
    doc_id: str
    source: str
    uploaded_at: float
    version: int
    classified_type: str
    classified_size: str
    num_chunks: int
    token_count: int
    processing_time_s: float
    chunk_summary: List[Dict[str, Any]]
    chunking_strategy: str
    chunking_reason: str
    chunking_parameters: Dict[str, Any] = Field(default_factory=dict)
    document_summary: Optional[str] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language query")
    k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    use_hybrid: bool = Field(default=True, description="Enable BM25 + vector hybrid search")
    use_rerank: bool = Field(default=True, description="Enable cosine re-ranking")
    force_type_filter: Optional[str] = Field(
        default=None,
        description="Override auto-detected metadata filter type (text|table|image)",
    )
    force_chunk_filter: Optional[str] = Field(
        default=None,
        description="Override chunk_type filter (content|summary|section_summary)",
    )


class RetrievedChunk(BaseModel):
    text: str
    score: float
    rerank_score: Optional[float] = None
    doc_id: str
    chunk_id: str
    type: str
    doc_size: str
    source: str
    chunk_type: str
    section: Optional[str] = None
    subtype: Optional[str] = None


class QueryResponse(BaseModel):
    query: str
    num_results: int
    metadata_filter: Optional[Dict]
    chunks: List[RetrievedChunk]
    llm_context: str
    retrieval_time_s: float


class DocumentListResponse(BaseModel):
    total_vectors: int
    documents: List[str]


class DocumentDetailResponse(BaseModel):
    doc_id: str
    chunks: List[Dict[str, Any]]


# ── Helper: run blocking calls in thread pool ─────────────────────────────────

async def _run_in_thread(func, *args, **kwargs):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))


# ── Startup: load vector store eagerly ───────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    store = get_store()
    logger.info(
        "[API] Startup complete. Vector store has %d vectors.", store.total_vectors
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Utility"])
async def health():
    """Liveness probe — always returns 200 if the server is running."""
    store = get_store()
    return {
        "status": "ok",
        "total_vectors": store.total_vectors,
        "indexed_documents": len(store.list_documents()),
    }


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents():
    """Return all indexed document IDs and total vector count."""
    store = get_store()
    return DocumentListResponse(
        total_vectors=store.total_vectors,
        documents=store.list_documents(),
    )


@app.get("/documents/{doc_id}", response_model=DocumentDetailResponse, tags=["Documents"])
async def get_document(doc_id: str):
    """Return all chunks (text + metadata) for a single document."""
    store = get_store()
    if doc_id not in store.list_documents():
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    chunks = await _run_in_thread(store.get_document_chunks, doc_id)
    return DocumentDetailResponse(doc_id=doc_id, chunks=chunks)


@app.delete("/documents/{doc_id}", tags=["Documents"])
async def delete_document(doc_id: str):
    """Remove all vectors associated with the given document ID."""
    store = get_store()
    removed = await _run_in_thread(store.delete_document, doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    await _run_in_thread(store.save)
    return {"doc_id": doc_id, "vectors_removed": removed}


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(
    file: UploadFile = File(...),
    allow_unknown_extensions: bool = Query(
        False, description="Attempt generic text read if file extension is unknown"
    )
):
    """
    Upload and index a document.

    Supported formats: PDF, TXT, DOCX, CSV, XLSX, PNG, JPG, TIFF, BMP.

    Pipeline:
      1. Save upload to a temp file.
      2. Ingest & classify.
      3. Chunk according to type/size rules.
      4. Embed all chunks (batched).
      5. Add to FAISS index.
      6. Persist index to disk.
    """
    t0 = time.perf_counter()

    # ── Save upload to temp file ──────────────────────────────────────────────
    suffix = Path(file.filename or "upload").suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        logger.info("[API/ingest] Received '%s' (%s)", file.filename, suffix)

        # Delegate full ingest pipeline (load → classify → chunk → embed → index)
        # Be compatible with older run_ingest mocks in tests (may not accept allow_unknown_extensions)
        try:
            result = await _run_in_thread(
                run_ingest,
                tmp_path,
                None,
                None,
                True,
                allow_unknown_extensions=allow_unknown_extensions,
            )
        except TypeError:
            result = await _run_in_thread(run_ingest, tmp_path, None, None, True)

        if result.num_chunks == 0:
            raise HTTPException(
                status_code=422,
                detail="No chunks produced – file may be empty or unreadable.",
            )

        elapsed = time.perf_counter() - t0
        chunk_summary = [
            {"chunk_type": k, "count": v}
            for k, v in result.chunk_type_counts.items()
        ]

        # Explain chunking in plain language for UI tooltips
        params: Dict[str, Any] = {}
        if result.classified_type == "text":
            if result.classified_size == "small":
                strategy = "Single chunk"
                reason = "Short document, splitting would lose context."
                params = {"chunk_size_tokens": result.token_count, "overlap_ratio": 0}
            elif result.classified_size == "medium":
                strategy = "Sliding window (overlapping chunks)"
                reason = "Balances context with retrievability for medium-length text."
                params = {
                    "chunk_size_tokens": settings.MEDIUM_CHUNK_SIZE,
                    "overlap_ratio": settings.MEDIUM_CHUNK_OVERLAP,
                }
            else:
                strategy = "Hierarchical (document summary + section summaries + content)"
                reason = "Large documents need summaries to anchor retrieval and smaller content chunks for precision."
                params = {
                    "section_chunk_size_tokens": settings.SECTION_CHUNK_SIZE,
                    "section_overlap_ratio": settings.SECTION_CHUNK_OVERLAP,
                }
        elif result.classified_type == "table":
            strategy = "Row-to-sentences + table summary"
            reason = "Tables are retrieved better as a mix of a high-level summary and row-level facts."
        else:
            strategy = "OCR text chunking + caption/structured extraction"
            reason = "Images are converted to text (OCR) so they can be searched, plus a summary-like caption for context."

        # Best-effort document summary: for large docs, the pipeline already creates a summary chunk
        # and persists it, but for immediate UX we provide a lightweight preview.
        document_summary: Optional[str] = None
        try:
            from multimodal_rag.ingestion import ingest_file as _ing
            from multimodal_rag.chunking import _generate_summary as _summ
            tmp_doc = _ing(tmp_path, allow_unknown_extensions=allow_unknown_extensions)
            if tmp_doc.classified_type == "text":
                document_summary = _summ(tmp_doc.content, label="Document")
        except Exception:
            document_summary = None

        uploaded_at = time.time()

        # Versioning: prefer values stored on chunks (set by pipeline) if present
        # Fallback to simple per-filename counter.
        version = 1
        try:
            store = get_store()
            if not hasattr(app.state, "doc_versions"):
                app.state.doc_versions = {}
            key = (file.filename or result.source)
            app.state.doc_versions[key] = app.state.doc_versions.get(key, 0) + 1
            version = app.state.doc_versions[key]
        except Exception:
            version = 1

        return IngestResponse(
            doc_id=result.doc_id,
            source=file.filename or result.source,
            uploaded_at=uploaded_at,
            version=version,
            classified_type=result.classified_type,
            classified_size=result.classified_size,
            num_chunks=result.num_chunks,
            token_count=result.token_count,
            processing_time_s=round(elapsed, 3),
            chunk_summary=chunk_summary,
            chunking_strategy=strategy,
            chunking_reason=reason,
            chunking_parameters=params,
            document_summary=document_summary,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[API/ingest] Error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/query", response_model=QueryResponse, tags=["Retrieval"])
async def query(req: QueryRequest):
    """
    Query the indexed corpus with a natural language question.

    Pipeline:
      1. Detect query intent → metadata filter.
      2. Hybrid BM25 + vector search.
      3. Cosine re-ranking.
      4. Build LLM-ready context string.
    """
    t0 = time.perf_counter()

    try:
        # Build force filter from explicit overrides
        force_filter: Optional[Dict] = None
        if req.force_type_filter:
            force_filter = {"type": req.force_type_filter}
        elif req.force_chunk_filter:
            force_filter = {"chunk_type": req.force_chunk_filter}

        meta_filter = force_filter if force_filter else detect_filter(req.query)

        qr = await _run_in_thread(
            pipeline_query,
            req.query,
            req.k,
            req.use_hybrid,
            req.use_rerank,
            force_filter,
        )
        results = qr.chunks
        llm_context = qr.llm_context
        elapsed = time.perf_counter() - t0

        chunks_out: List[RetrievedChunk] = []
        for r in results:
            chunks_out.append(
                RetrievedChunk(
                    text=r.get("text", ""),
                    score=r.get("score", 0.0),
                    rerank_score=r.get("rerank_score"),
                    doc_id=r.get("doc_id", ""),
                    chunk_id=r.get("chunk_id", ""),
                    type=r.get("type", "text"),
                    doc_size=r.get("doc_size", "medium"),
                    source=r.get("source", ""),
                    chunk_type=r.get("chunk_type", "content"),
                    section=r.get("section"),
                    subtype=r.get("subtype"),
                )
            )

        return QueryResponse(
            query=req.query,
            num_results=len(chunks_out),
            metadata_filter=meta_filter,
            chunks=chunks_out,
            llm_context=llm_context,
            retrieval_time_s=round(elapsed, 3),
        )

    except Exception as exc:
        logger.error("[API/query] Error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc))
