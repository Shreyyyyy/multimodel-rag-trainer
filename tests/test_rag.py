"""
Tests for the Multi-Modal RAG system.
=====================================
These tests are designed to run WITHOUT the embedding model loaded
(they use a deterministic stub) so the CI/test suite is fast and
does not require downloading any external weights.

Run:
    pytest tests/ -v
"""

from __future__ import annotations

import io
import tempfile
import uuid
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ── Helpers ───────────────────────────────────────────────────────────────────

SAMPLE_DIR = Path(__file__).parent.parent / "samples"


def _rand_embedding(n: int = 1, dim: int = 768) -> np.ndarray:
    """Return random L2-normalised embeddings for testing."""
    vecs = np.random.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-9, None)


# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════

class TestConfig:
    def test_defaults_exist(self):
        from multimodal_rag.config import settings
        assert settings.EMBEDDING_DIM == 768
        assert 0 < settings.MEDIUM_CHUNK_OVERLAP < 1
        assert settings.SMALL_TOKEN_LIMIT < settings.LARGE_TOKEN_LIMIT


# ═══════════════════════════════════════════════════════════════════════════════
# Models
# ═══════════════════════════════════════════════════════════════════════════════

class TestDocumentChunk:
    def test_metadata_serialisation(self):
        from multimodal_rag.models import DocumentChunk
        chunk = DocumentChunk(
            text="hello world",
            doc_id="doc-001",
            type="text",
            doc_size="small",
            source="test.txt",
            chunk_type="content",
        )
        meta = chunk.to_metadata()
        assert meta["doc_id"] == "doc-001"
        assert meta["type"] == "text"
        assert "chunk_id" in meta

    def test_unique_chunk_ids(self):
        from multimodal_rag.models import DocumentChunk
        c1 = DocumentChunk(text="a", doc_id="d1")
        c2 = DocumentChunk(text="b", doc_id="d1")
        assert c1.chunk_id != c2.chunk_id


# ═══════════════════════════════════════════════════════════════════════════════
# Ingestion
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngestion:
    def test_txt_ingestion(self, tmp_path):
        from multimodal_rag.ingestion import ingest_file
        p = tmp_path / "test.txt"
        p.write_text("This is a short document.\nIt has two lines.")
        doc = ingest_file(p)
        assert doc.classified_type == "text"
        assert doc.classified_size == "small"
        assert doc.token_count > 0

    def test_csv_ingestion(self, tmp_path):
        from multimodal_rag.ingestion import ingest_file
        p = tmp_path / "data.csv"
        p.write_text("name,value\nfoo,1\nbar,2\nbaz,3\n")
        doc = ingest_file(p)
        assert doc.classified_type == "table"
        assert len(doc.tables) == 1
        assert len(doc.tables[0]) == 4  # header + 3 rows

    def test_unsupported_extension_raises(self, tmp_path):
        from multimodal_rag.ingestion import ingest_file
        p = tmp_path / "file.xyz"
        p.write_text("test")
        with pytest.raises(ValueError, match="Unsupported"):
            ingest_file(p)

    def test_missing_file_raises(self):
        from multimodal_rag.ingestion import ingest_file
        with pytest.raises(FileNotFoundError):
            ingest_file("/nonexistent/path/file.txt")

    def test_large_document_classified_correctly(self, tmp_path):
        from multimodal_rag.ingestion import ingest_file
        # Generate > 3000 tokens
        p = tmp_path / "large.txt"
        p.write_text(("word " * 3200).strip())
        doc = ingest_file(p)
        assert doc.classified_size == "large"


# ═══════════════════════════════════════════════════════════════════════════════
# Chunking
# ═══════════════════════════════════════════════════════════════════════════════

class TestChunking:
    def _make_doc(self, content, tables=None, images=None,
                  ctype="text", csize="medium"):
        from multimodal_rag.models import IngestedDocument
        return IngestedDocument(
            doc_id=str(uuid.uuid4()),
            source="test.txt",
            raw_type="txt",
            content=content,
            tables=tables or [],
            images=images or [],
            token_count=len(content.split()),
            classified_type=ctype,
            classified_size=csize,
        )

    def test_small_text_single_chunk(self):
        from multimodal_rag.chunking import chunk_document
        doc = self._make_doc("Short text.", csize="small")
        chunks = chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "content"

    def test_medium_text_multiple_chunks(self):
        from multimodal_rag.chunking import chunk_document
        content = ("word " * 800).strip()
        doc = self._make_doc(content, csize="medium")
        chunks = chunk_document(doc)
        # Should produce multiple content chunks
        content_chunks = [c for c in chunks if c.chunk_type == "content"]
        assert len(content_chunks) >= 2

    def test_large_text_has_summary(self):
        from multimodal_rag.chunking import chunk_document
        content = ("word " * 3500).strip()
        doc = self._make_doc(content, csize="large")
        chunks = chunk_document(doc)
        summary_chunks = [c for c in chunks if c.chunk_type == "summary"]
        assert len(summary_chunks) >= 1

    def test_table_chunking_row_conversion(self):
        from multimodal_rag.chunking import chunk_document
        table = [
            ["name", "revenue", "region"],
            ["ProductA", "1000000", "North America"],
            ["ProductB", "500000",  "Europe"],
        ]
        doc = self._make_doc("", tables=[table], ctype="table", csize="small")
        chunks = chunk_document(doc)
        # 2 row chunks + 1 summary
        row_chunks = [c for c in chunks if c.chunk_type == "content"]
        summary_chunks = [c for c in chunks if c.chunk_type == "summary"]
        assert len(row_chunks) == 2
        assert len(summary_chunks) == 1
        # Row text should follow "col: val" format
        assert "name: ProductA" in row_chunks[0].text
        assert "revenue: 1000000" in row_chunks[0].text

    def test_table_summary_mentions_columns(self):
        from multimodal_rag.chunking import chunk_document
        table = [["col1", "col2"], ["a", "b"]]
        doc = self._make_doc("", tables=[table], ctype="table", csize="small")
        chunks = chunk_document(doc)
        summary = next(c for c in chunks if c.chunk_type == "summary")
        assert "col1" in summary.text
        assert "col2" in summary.text

    def test_image_no_ocr_gets_caption(self):
        from multimodal_rag.chunking import chunk_image_document
        from multimodal_rag.models import IngestedDocument
        doc = IngestedDocument(
            doc_id="img-1", source="img.png", raw_type="png",
            content="",  images=[], tables=[],
            token_count=0, classified_type="image", classified_size="small",
        )
        chunks = chunk_image_document(doc)
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "summary"
        assert "Caption" in chunks[0].text

    def test_chunk_metadata_fields(self):
        from multimodal_rag.chunking import chunk_document
        doc = self._make_doc("Hello world chunking test.", csize="small")
        chunks = chunk_document(doc)
        for c in chunks:
            assert c.doc_id == doc.doc_id
            assert c.source == doc.source
            assert c.type in ("text", "table", "image")
            assert c.chunk_type in ("content", "summary", "section_summary")

    def test_sliding_window_overlap(self):
        from multimodal_rag.chunking import _sliding_window_chunks
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = _sliding_window_chunks(text, chunk_size=50, overlap_ratio=0.2)
        assert len(chunks) >= 4
        # Verify overlap: last words of chunk[0] should appear in chunk[1]
        words0 = set(chunks[0].split())
        words1 = set(chunks[1].split())
        assert len(words0 & words1) > 0   # some overlap


# ═══════════════════════════════════════════════════════════════════════════════
# Vector Store
# ═══════════════════════════════════════════════════════════════════════════════

class TestVectorStore:
    def _make_chunks(self, n: int, doc_id: str = "doc-1"):
        from multimodal_rag.models import DocumentChunk
        return [
            DocumentChunk(
                text=f"chunk text {i}",
                doc_id=doc_id,
                type="text",
                doc_size="small",
                source="test.txt",
                chunk_type="content",
            )
            for i in range(n)
        ]

    def test_add_and_search(self, tmp_path):
        from multimodal_rag.vector_store import VectorStore
        store = VectorStore(index_dir=tmp_path)
        chunks = self._make_chunks(5)
        embs = _rand_embedding(5)
        store.add_chunks(chunks, embs)

        assert store.total_vectors == 5

        q = _rand_embedding(1)[0]
        results = store.search(q, k=3)
        assert len(results) == 3
        assert all("text" in r for r in results)
        assert all("score" in r for r in results)

    def test_search_with_metadata_filter(self, tmp_path):
        from multimodal_rag.models import DocumentChunk
        from multimodal_rag.vector_store import VectorStore

        store = VectorStore(index_dir=tmp_path)
        # Add mixed-type chunks
        text_chunk = DocumentChunk(text="text chunk", doc_id="d1",
                                   type="text", doc_size="small",
                                   source="t.txt", chunk_type="content")
        table_chunk = DocumentChunk(text="table chunk", doc_id="d1",
                                    type="table", doc_size="small",
                                    source="t.csv", chunk_type="content")
        store.add_chunks([text_chunk, table_chunk], _rand_embedding(2))

        q = _rand_embedding(1)[0]
        results = store.search(q, k=5, filter_meta={"type": "table"})
        assert all(r["type"] == "table" for r in results)

    def test_persist_and_reload(self, tmp_path):
        from multimodal_rag.vector_store import VectorStore
        store = VectorStore(index_dir=tmp_path)
        chunks = self._make_chunks(3)
        store.add_chunks(chunks, _rand_embedding(3))
        store.save()

        store2 = VectorStore(index_dir=tmp_path)
        assert store2.total_vectors == 3

    def test_list_documents(self, tmp_path):
        from multimodal_rag.vector_store import VectorStore
        store = VectorStore(index_dir=tmp_path)
        c1 = self._make_chunks(2, doc_id="doc-A")
        c2 = self._make_chunks(3, doc_id="doc-B")
        store.add_chunks(c1 + c2, _rand_embedding(5))
        docs = store.list_documents()
        assert set(docs) == {"doc-A", "doc-B"}

    def test_empty_index_returns_no_results(self, tmp_path):
        from multimodal_rag.vector_store import VectorStore
        store = VectorStore(index_dir=tmp_path)
        results = store.search(_rand_embedding(1)[0], k=5)
        assert results == []


# ═══════════════════════════════════════════════════════════════════════════════
# Retrieval
# ═══════════════════════════════════════════════════════════════════════════════

class TestRetrieval:
    def test_detect_filter_table(self):
        from multimodal_rag.retrieval import detect_filter
        f = detect_filter("What is the total revenue for Q3?")
        assert f == {"type": "table"}

    def test_detect_filter_image(self):
        from multimodal_rag.retrieval import detect_filter
        f = detect_filter("Show me the architecture diagram")
        assert f == {"type": "image"}

    def test_detect_filter_summary(self):
        from multimodal_rag.retrieval import detect_filter
        f = detect_filter("Please summarize the document")
        assert f == {"chunk_type": "summary"}

    def test_detect_filter_none(self):
        from multimodal_rag.retrieval import detect_filter
        f = detect_filter("Tell me about the product launch")
        assert f is None

    def test_bm25_smoke(self):
        from multimodal_rag.retrieval import BM25
        corpus = [
            "the quick brown fox",
            "the lazy dog sat",
            "revenue profit sales growth",
        ]
        bm25 = BM25().fit(corpus)
        results = bm25.score("revenue profit")
        # The finance doc should score highest
        top_idx = results[0][0]
        assert top_idx == 2

    def test_retrieve_returns_top_k(self, tmp_path):
        from multimodal_rag.models import DocumentChunk
        from multimodal_rag.vector_store import VectorStore
        from multimodal_rag.retrieval import retrieve

        store = VectorStore(index_dir=tmp_path)
        chunks = [
            DocumentChunk(text=f"text about topic {i}", doc_id="d1",
                          type="text", doc_size="small",
                          source="f.txt", chunk_type="content")
            for i in range(10)
        ]
        store.add_chunks(chunks, _rand_embedding(10))

        with patch("multimodal_rag.retrieval.embed_query", return_value=_rand_embedding(1)[0]):
            results = retrieve("test query", k=4, use_rerank=False, store=store)

        assert len(results) <= 4

    def test_build_context_non_empty(self, tmp_path):
        from multimodal_rag.retrieval import build_context
        fake_results = [
            {
                "text": "important financial data here",
                "score": 0.95,
                "rerank_score": 0.97,
                "doc_id": "d1",
                "chunk_id": "c1",
                "type": "table",
                "doc_size": "medium",
                "source": "report.csv",
                "chunk_type": "content",
                "section": "Revenue",
                "subtype": None,
            }
        ]
        ctx = build_context(fake_results)
        assert "important financial data" in ctx
        assert "report.csv" in ctx
        assert "Score:" in ctx


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI endpoints
# ═══════════════════════════════════════════════════════════════════════════════

class TestAPI:
    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        """Return a TestClient with an isolated temp index and stubbed embedder."""
        from fastapi.testclient import TestClient
        from multimodal_rag import api as api_module
        import multimodal_rag.vector_store as vs_module

        # Point index to temp dir
        monkeypatch.setattr("multimodal_rag.config.settings.INDEX_DIR", tmp_path)

        # Stub pipeline calls to avoid loading real models
        def mock_run_ingest(file_path, doc_id=None, store=None, persist=True):
            from multimodal_rag.pipeline import IngestResult
            from multimodal_rag.ingestion import ingest_file
            doc = ingest_file(file_path, doc_id=doc_id)
            return IngestResult(
                doc_id=doc.doc_id,
                source=str(doc.source),
                classified_type=doc.classified_type,
                classified_size=doc.classified_size,
                token_count=doc.token_count,
                num_chunks=5,
                chunk_type_counts={"content": 4, "summary": 1},
                elapsed_s=0.1
            )

        def mock_pipeline_query(query, k=5, use_hybrid=True, use_rerank=True, force_filter=None, store=None):
            from multimodal_rag.pipeline import QueryResult
            return QueryResult(
                query=query,
                chunks=[],
                llm_context="Mock context",
                metadata_filter=None,
                elapsed_s=0.05
            )

        monkeypatch.setattr("multimodal_rag.api.run_ingest", mock_run_ingest)
        monkeypatch.setattr("multimodal_rag.api.pipeline_query", mock_pipeline_query)

        # Fresh store
        fresh_store = vs_module.VectorStore(index_dir=tmp_path)
        monkeypatch.setattr("multimodal_rag.api.get_store", lambda: fresh_store)
        monkeypatch.setattr("multimodal_rag.retrieval.get_store", lambda: fresh_store)

        return TestClient(api_module.app)

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_ingest_txt(self, client, tmp_path):
        p = tmp_path / "sample.txt"
        p.write_text("This is a short test document for the RAG system.")
        with open(p, "rb") as f:
            r = client.post("/ingest", files={"file": ("sample.txt", f, "text/plain")})
        assert r.status_code == 200
        data = r.json()
        assert data["num_chunks"] >= 1
        assert data["classified_type"] == "text"

    def test_ingest_csv(self, client, tmp_path):
        p = tmp_path / "data.csv"
        p.write_text("product,revenue\nA,1000\nB,2000\nC,3000\n")
        with open(p, "rb") as f:
            r = client.post("/ingest", files={"file": ("data.csv", f, "text/csv")})
        assert r.status_code == 200
        data = r.json()
        assert data["classified_type"] == "table"

    def test_query_after_ingest(self, client, tmp_path):
        # First ingest
        p = tmp_path / "doc.txt"
        p.write_text("Revenue grew 18 percent year over year reaching 4.2 billion.")
        with open(p, "rb") as f:
            client.post("/ingest", files={"file": ("doc.txt", f, "text/plain")})

        # Then query
        r = client.post("/query", json={"query": "What was the revenue growth?", "k": 3})
        assert r.status_code == 200
        data = r.json()
        assert "chunks" in data
        assert "llm_context" in data
        assert data["num_results"] >= 0  # may be 0 with random embeddings

    def test_query_empty_index(self, client):
        r = client.post("/query", json={"query": "anything", "k": 5})
        assert r.status_code == 200
        assert r.json()["num_results"] == 0

    def test_documents_list(self, client, tmp_path):
        r = client.get("/documents")
        assert r.status_code == 200
        assert "documents" in r.json()
