"""
Pipeline Orchestrator
=====================
A single callable surface that wires ingestion → chunking → embedding →
indexing together.  The API and example scripts can both call this instead
of duplicating the multi-step logic.

This module also owns the document-level pipeline for query time so
the API stays thin and stateless.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from multimodal_rag.chunking import chunk_document
from multimodal_rag.embeddings import embed_query, embed_texts
from multimodal_rag.ingestion import ingest_file
from multimodal_rag.logger import logger
from multimodal_rag.models import DocumentChunk, IngestedDocument
from multimodal_rag.retrieval import build_context, detect_filter, retrieve
from multimodal_rag.vector_store import VectorStore, get_store


# ── Ingest result dataclass ───────────────────────────────────────────────────

@dataclass
class IngestResult:
    doc_id: str
    source: str
    classified_type: str
    classified_size: str
    token_count: int
    num_chunks: int
    chunk_type_counts: Dict[str, int]
    elapsed_s: float


# ── Query result dataclass ────────────────────────────────────────────────────

@dataclass
class QueryResult:
    query: str
    chunks: List[Dict]
    llm_context: str
    metadata_filter: Optional[Dict]
    elapsed_s: float


# ── Pipeline functions ────────────────────────────────────────────────────────

def run_ingest(
    file_path: str | Path,
    doc_id: Optional[str] = None,
    store: Optional[VectorStore] = None,
    persist: bool = True,
    allow_unknown_extensions: bool = False,
) -> IngestResult:
    """
    Full ingestion pipeline from file path to indexed vectors.

    Parameters
    ----------
    file_path : path to the source document
    doc_id    : optional pre-assigned document id
    store     : VectorStore instance (uses singleton if None)
    persist   : whether to save the index to disk after adding

    Returns
    -------
    IngestResult with statistics about what was indexed
    """
    store = store or get_store()
    t0 = time.perf_counter()

    # 1. Load & classify
    doc: IngestedDocument = ingest_file(
        file_path, doc_id=doc_id, allow_unknown_extensions=allow_unknown_extensions
    )

    # 2. Chunk
    chunks: List[DocumentChunk] = chunk_document(doc)

    # Attach versioning/audit info to each chunk
    uploaded_at = time.time()
    # simple per-source version counter (best-effort, in-memory)
    if not hasattr(run_ingest, "_versions"):
        run_ingest._versions = {}  # type: ignore[attr-defined]
    key = str(doc.source)
    run_ingest._versions[key] = run_ingest._versions.get(key, 0) + 1  # type: ignore[attr-defined]
    version = run_ingest._versions[key]  # type: ignore[attr-defined]
    for c in chunks:
        c.uploaded_at = uploaded_at
        c.version = version
    if not chunks:
        raise ValueError(f"No chunks produced from '{file_path}'. File may be empty.")

    # 3. Embed
    texts = [c.text for c in chunks]
    embeddings: np.ndarray = embed_texts(texts, task="document")

    # 4. Index
    store.add_chunks(chunks, embeddings)
    if persist:
        store.save()

    elapsed = time.perf_counter() - t0

    # Build chunk-type summary
    from collections import Counter
    type_counts = dict(Counter(c.chunk_type for c in chunks))

    logger.info(
        "[Pipeline/ingest] doc_id=%s  type=%s  size=%s  chunks=%d  elapsed=%.2fs",
        doc.doc_id, doc.classified_type, doc.classified_size, len(chunks), elapsed,
    )

    return IngestResult(
        doc_id=doc.doc_id,
        source=str(doc.source),
        classified_type=doc.classified_type,
        classified_size=doc.classified_size,
        token_count=doc.token_count,
        num_chunks=len(chunks),
        chunk_type_counts=type_counts,
        elapsed_s=round(elapsed, 3),
    )


def run_query(
    query: str,
    k: int = 5,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    force_filter: Optional[Dict] = None,
    store: Optional[VectorStore] = None,
) -> QueryResult:
    """
    Full retrieval pipeline from query string to ranked chunks + LLM context.

    Parameters
    ----------
    query        : natural language question
    k            : number of final results
    use_hybrid   : blend BM25 + vector
    use_rerank   : apply cosine re-scoring
    force_filter : metadata filter override (e.g. {"type": "table"})
    store        : VectorStore instance (uses singleton if None)

    Returns
    -------
    QueryResult with ranked chunks, LLM context, and timing
    """
    store = store or get_store()
    t0 = time.perf_counter()

    meta_filter = force_filter if force_filter is not None else detect_filter(query)

    chunks = retrieve(
        query,
        k=k,
        force_filter=force_filter,
        use_hybrid=use_hybrid,
        use_rerank=use_rerank,
        store=store,
    )

    context = build_context(chunks)
    elapsed = time.perf_counter() - t0

    logger.info(
        "[Pipeline/query] query='%s'  results=%d  filter=%s  elapsed=%.3fs",
        query[:60], len(chunks), meta_filter, elapsed,
    )

    return QueryResult(
        query=query,
        chunks=chunks,
        llm_context=context,
        metadata_filter=meta_filter,
        elapsed_s=round(elapsed, 3),
    )
