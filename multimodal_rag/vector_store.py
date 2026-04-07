"""
Vector Store Module
===================
Wraps a FAISS index with persistent metadata and full-text storage.

Architecture
------------
  •  FAISS IndexFlatIP  — inner-product search (≡ cosine when embeddings are
     L2-normalised, which our embedding module guarantees).
  •  Parallel JSON side-car  — stores DocumentChunk metadata + raw text so
     we can reconstruct objects without hitting the embedding model again.
  •  Persistence — index and metadata are saved/loaded from INDEX_DIR so
     the server survives restarts without re-indexing.

Thread safety
-------------
  A threading.Lock guards all mutations.  FAISS search is read-only and
  safe to call concurrently.
"""

from __future__ import annotations

import json
import pickle
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    faiss = None  # type: ignore

from multimodal_rag.config import settings
from multimodal_rag.logger import logger
from multimodal_rag.models import DocumentChunk

# ── File names inside INDEX_DIR ────────────────────────────────────────────────
_FAISS_FILE = "faiss.index"
_META_FILE  = "metadata.json"
_TEXT_FILE  = "texts.pkl"


class VectorStore:
    """
    FAISS-backed vector store with full metadata and text retrieval.

    Usage
    -----
    store = VectorStore()
    store.add_chunks(chunks, embeddings)   # np.ndarray (N, D)
    results = store.search(query_vec, k=5)
    store.save()
    """

    def __init__(self, index_dir: Optional[Path] = None):
        if not HAS_FAISS:
            raise ImportError(
                "faiss-cpu (or faiss-gpu) is required for the vector store. "
                "Install with:  pip install faiss-cpu"
            )

        self._dir = Path(index_dir or settings.INDEX_DIR)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        # In-memory structures
        self._index: Optional[faiss.Index] = None    # FAISS index
        self._metadata: List[Dict] = []              # parallel list of metadata dicts
        self._texts: List[str] = []                  # parallel list of raw texts
        self._doc_ids: Dict[str, List[int]] = {}     # doc_id → list of vector positions

        self._load_or_create()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _load_or_create(self) -> None:
        faiss_path = self._dir / _FAISS_FILE
        meta_path  = self._dir / _META_FILE
        text_path  = self._dir / _TEXT_FILE

        if faiss_path.exists() and meta_path.exists() and text_path.exists():
            try:
                self._index = faiss.read_index(str(faiss_path))
                with open(meta_path, "r", encoding="utf-8") as f:
                    self._metadata = json.load(f)
                with open(text_path, "rb") as f:
                    self._texts = pickle.load(f)
                # Rebuild doc_id map
                for i, meta in enumerate(self._metadata):
                    doc_id = meta.get("doc_id", "")
                    self._doc_ids.setdefault(doc_id, []).append(i)
                logger.info(
                    "[VectorStore] Loaded %d vectors from %s",
                    self._index.ntotal, self._dir,
                )
                return
            except Exception as exc:
                logger.warning("[VectorStore] Load failed (%s); creating fresh index.", exc)

        # Create a new flat-IP index
        self._index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
        self._metadata = []
        self._texts = []
        logger.info("[VectorStore] Created new FAISS IndexFlatIP(dim=%d)", settings.EMBEDDING_DIM)

    def save(self) -> None:
        """Persist index + metadata to disk."""
        with self._lock:
            faiss.write_index(self._index, str(self._dir / _FAISS_FILE))
            with open(self._dir / _META_FILE, "w", encoding="utf-8") as f:
                json.dump(self._metadata, f, indent=2, default=str)
            with open(self._dir / _TEXT_FILE, "wb") as f:
                pickle.dump(self._texts, f)
        logger.info("[VectorStore] Saved %d vectors to %s", self._index.ntotal, self._dir)

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: np.ndarray,
    ) -> None:
        """
        Add a batch of DocumentChunks with their embeddings.

        Parameters
        ----------
        chunks     : list of DocumentChunk objects
        embeddings : float32 array, shape (len(chunks), EMBEDDING_DIM)
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings."
            )
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        with self._lock:
            base = self._index.ntotal
            self._index.add(embeddings)
            for i, (chunk, _) in enumerate(zip(chunks, embeddings)):
                pos = base + i
                self._metadata.append(chunk.to_metadata())
                self._texts.append(chunk.text)
                self._doc_ids.setdefault(chunk.doc_id, []).append(pos)

        logger.debug("[VectorStore] Added %d vectors (total=%d)", len(chunks), self._index.ntotal)

    def delete_document(self, doc_id: str) -> int:
        """
        Remove all vectors belonging to a document.
        Returns the number of vectors removed.

        Note: FAISS IndexFlatIP supports remove_ids only via IDMap.
        We rebuild the index on deletion (acceptable for prototype scale).
        """
        positions = set(self._doc_ids.pop(doc_id, []))
        if not positions:
            logger.warning("[VectorStore] doc_id=%s not found for deletion.", doc_id)
            return 0

        with self._lock:
            keep = [i for i in range(len(self._texts)) if i not in positions]
            old_texts = self._texts
            old_meta  = self._metadata

            # Rebuild index
            new_index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
            # Re-fetch vectors from old index
            all_vecs = np.zeros((self._index.ntotal, settings.EMBEDDING_DIM), dtype=np.float32)
            faiss.extract_index_ivf   # probe available; use reconstruct instead
            for i in keep:
                vec = np.zeros((1, settings.EMBEDDING_DIM), dtype=np.float32)
                self._index.reconstruct(i, vec[0])
                new_index.add(vec)

            self._index    = new_index
            self._texts    = [old_texts[i] for i in keep]
            self._metadata = [old_meta[i]  for i in keep]
            # Rebuild doc_id map with new positions
            self._doc_ids = {}
            for new_pos, orig_pos in enumerate(keep):
                d_id = self._metadata[new_pos].get("doc_id", "")
                self._doc_ids.setdefault(d_id, []).append(new_pos)

        removed = len(positions)
        logger.info("[VectorStore] Removed %d vectors for doc_id=%s", removed, doc_id)
        return removed

    # ── Read ──────────────────────────────────────────────────────────────────

    def search(
        self,
        query_vec: np.ndarray,
        k: int = 5,
        filter_meta: Optional[Dict] = None,
    ) -> List[Dict]:
        """Retrieve top-k chunks."""
        """
        Retrieve top-k chunks.

        Parameters
        ----------
        query_vec   : 1-D float32 array of shape (EMBEDDING_DIM,)
        k           : number of results
        filter_meta : optional key→value pairs to pre-filter candidates.
                      Only vectors whose metadata matches ALL pairs are searched.

        Returns
        -------
        List of dicts: {text, score, **metadata}
        """
        if self._index.ntotal == 0:
            logger.warning("[VectorStore] Index is empty; returning no results.")
            return []

        query_vec = np.array(query_vec, dtype=np.float32).reshape(1, -1)

        # ── Pre-filter: build subset index if filter_meta is non-empty ────────
        if filter_meta:
            candidate_positions = [
                i for i, m in enumerate(self._metadata)
                if all(m.get(k) == v for k, v in filter_meta.items())
            ]
            if not candidate_positions:
                logger.debug("[VectorStore] No candidates after filter %s", filter_meta)
                return []

            # Rebuild a small temporary index from filtered positions
            sub_vecs = np.zeros(
                (len(candidate_positions), settings.EMBEDDING_DIM), dtype=np.float32
            )
            for new_i, orig_i in enumerate(candidate_positions):
                self._index.reconstruct(orig_i, sub_vecs[new_i])

            sub_index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
            sub_index.add(sub_vecs)
            effective_k = min(k, len(candidate_positions))
            scores_arr, local_ids = sub_index.search(query_vec, effective_k)
            scores  = scores_arr[0]
            indices = [candidate_positions[lid] for lid in local_ids[0] if lid >= 0]
        else:
            effective_k = min(k, self._index.ntotal)
            scores_arr, id_arr = self._index.search(query_vec, effective_k)
            scores  = scores_arr[0]
            indices = [i for i in id_arr[0] if i >= 0]

        results = []
        for score, idx in zip(scores, indices):
            results.append({
                "text":  self._texts[idx],
                "score": float(score),
                **self._metadata[idx],
            })

        logger.debug("[VectorStore] search returned %d results", len(results))
        return results

    # ── Utilities ─────────────────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index else 0

    def get_doc_chunk_count(self, doc_id: str) -> int:
        return len(self._doc_ids.get(doc_id, []))

    def list_documents(self) -> List[str]:
        return list(self._doc_ids.keys())

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Return all stored chunks (text + metadata) for a given doc_id."""
        positions = self._doc_ids.get(doc_id, [])
        out: List[Dict] = []
        for idx in positions:
            out.append({
                "text": self._texts[idx],
                **self._metadata[idx],
            })
        return out


# ── Module-level singleton ────────────────────────────────────────────────────

_store: Optional[VectorStore] = None


def get_store() -> VectorStore:
    """Return the shared VectorStore singleton (creates it on first call)."""
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
