"""
Retrieval Module
================
Implements a three-stage pipeline:

  1. Metadata-guided pre-filtering  (query-intent detection)
  2. Hybrid search  = BM25  +  FAISS vector similarity
  3. Cosine re-scoring / reranking of candidates

Query-intent rules
------------------
  Query contains "revenue" / "profit" / "table"  → prefer type=table
  Query contains "diagram" / "chart" / "image"   → prefer type=image
  Query contains "summarize" / "summary"         → prefer chunk_type=summary
  Default: no pre-filter (search all)

Hybrid search
-------------
  BM25 scores are fused with cosine scores via a configurable weight:
      hybrid_score = α * cosine_score + (1-α) * bm25_norm_score
  where α = VECTOR_WEIGHT (default 0.7).

Reranking
---------
  After fusion, results are re-sorted by hybrid score (descending).
  For the bonus reranking requirement we also do a final cosine re-score
  against a slightly expanded candidate pool (2×k), then trim to k.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from multimodal_rag.config import settings
from multimodal_rag.embeddings import embed_query
from multimodal_rag.logger import logger
from multimodal_rag.vector_store import VectorStore, get_store

# ── BM25 implementation (pure-Python, no extra deps) ─────────────────────────

class BM25:
    """
    Okapi BM25 over a corpus of strings.
    Built on demand from the vector store's text corpus.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self._corpus_tokens: List[List[str]] = []
        self._N  = 0
        self._avgdl = 0.0
        self._idf: Dict[str, float] = {}
        self._tf:  List[Dict[str, int]] = []

    def fit(self, texts: List[str]) -> "BM25":
        self._corpus_tokens = [t.lower().split() for t in texts]
        self._N = len(self._corpus_tokens)
        dl = [len(toks) for toks in self._corpus_tokens]
        self._avgdl = sum(dl) / max(self._N, 1)

        # Document frequency
        df: Dict[str, int] = defaultdict(int)
        for toks in self._corpus_tokens:
            for tok in set(toks):
                df[tok] += 1

        # IDF (classic BM25 formula, Lucene-style floor at 0)
        self._idf = {
            tok: math.log(1 + (self._N - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

        # Term frequency per doc
        self._tf = []
        for toks in self._corpus_tokens:
            freq: Dict[str, int] = defaultdict(int)
            for tok in toks:
                freq[tok] += 1
            self._tf.append(dict(freq))

        return self

    def score(self, query: str, top_n: int = 50) -> List[Tuple[int, float]]:
        """Return (doc_index, score) pairs sorted by score desc."""
        if self._N == 0:
            return []
        qtoks = query.lower().split()
        scores: List[float] = []
        for i, toks in enumerate(self._corpus_tokens):
            dl = len(toks)
            s = 0.0
            for qt in qtoks:
                tf  = self._tf[i].get(qt, 0)
                idf = self._idf.get(qt, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self._avgdl, 1))
                s += idf * (tf * (self.k1 + 1)) / max(denom, 1e-9)
            scores.append(s)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, sc) for idx, sc in ranked[:top_n] if sc > 0]


# ── Query intent detection ─────────────────────────────────────────────────────

_TABLE_TERMS  = re.compile(
    r"\b(revenue|profit|loss|sales|expense|cost|price|data|stat|count|"
    r"average|total|sum|number|figure|percentage|percent|ratio|rate|"
    r"column|row|table|sheet|csv)\b",
    re.IGNORECASE,
)
_IMAGE_TERMS  = re.compile(
    r"\b(diagram|chart|graph|image|figure|photo|picture|visual|scan|"
    r"illustration|drawing|plot)\b",
    re.IGNORECASE,
)
_SUMMARY_TERMS = re.compile(
    r"\b(summarize|summary|overview|brief|abstract|gist|tldr|outline)\b",
    re.IGNORECASE,
)


def detect_filter(query: str) -> Optional[Dict]:
    """
    Return a metadata filter dict based on query intent, or None for no filter.
    Priority: summary > table > image > None.
    """
    if _SUMMARY_TERMS.search(query):
        logger.debug("[Retrieval] Intent → chunk_type=summary")
        return {"chunk_type": "summary"}
    if _TABLE_TERMS.search(query):
        logger.debug("[Retrieval] Intent → type=table")
        return {"type": "table"}
    if _IMAGE_TERMS.search(query):
        logger.debug("[Retrieval] Intent → type=image")
        return {"type": "image"}
    return None


# ── Cosine re-ranker ──────────────────────────────────────────────────────────

def _cosine_rerank(
    query_vec: np.ndarray,
    results: List[Dict],
    store: VectorStore,
) -> List[Dict]:
    """
    Re-score results against the query vector using dot product
    (embeddings are already L2-normalised → dot ≡ cosine).
    Also blends with the existing score for stability.
    """
    if not results:
        return results

    for r in results:
        # Fetch stored vector via reconstruct
        chunk_id = r.get("chunk_id", "")
        # Find position in store metadata
        pos = next(
            (i for i, m in enumerate(store._metadata) if m.get("chunk_id") == chunk_id),
            None,
        )
        if pos is None:
            r["rerank_score"] = r.get("score", 0.0)
            continue
        vec = np.zeros(settings.EMBEDDING_DIM, dtype=np.float32)
        store._index.reconstruct(pos, vec)
        cosine = float(np.dot(query_vec, vec))
        # Blend: 60% cosine re-score + 40% original
        r["rerank_score"] = 0.6 * cosine + 0.4 * r.get("score", 0.0)

    results.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
    logger.debug("[Retrieval] Re-ranked %d results", len(results))
    return results


# ── Main retrieval function ───────────────────────────────────────────────────

def retrieve(
    query: str,
    k: int = None,
    force_filter: Optional[Dict] = None,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    store: Optional[VectorStore] = None,
) -> List[Dict]:
    """
    Full retrieval pipeline.

    Parameters
    ----------
    query        : natural language question
    k            : number of final results (defaults to settings.TOP_K)
    force_filter : override auto-detected metadata filter
    use_hybrid   : whether to blend BM25 scores with vector scores
    use_rerank   : whether to apply cosine re-scoring after hybrid fusion
    store        : VectorStore instance (uses singleton if None)

    Returns
    -------
    List of result dicts with keys: text, score, rerank_score, **metadata
    """
    k = k or settings.TOP_K
    store = store or get_store()

    logger.info("[Retrieval] query='%s'  k=%d  hybrid=%s  rerank=%s",
                query, k, use_hybrid, use_rerank)

    if store.total_vectors == 0:
        logger.warning("[Retrieval] Index is empty.")
        return []

    # ── Step 1: embed query ───────────────────────────────────────────────────
    query_vec = embed_query(query)  # shape (D,)

    # ── Step 2: metadata pre-filter ───────────────────────────────────────────
    meta_filter = force_filter if force_filter is not None else detect_filter(query)
    logger.info("[Retrieval] metadata filter: %s", meta_filter)

    # ── Step 3: vector search (expanded pool for reranking) ───────────────────
    pool_k = min(k * 2, store.total_vectors)   # larger pool for hybrid/rerank
    vector_results = store.search(query_vec, k=pool_k, filter_meta=meta_filter)

    if not vector_results:
        logger.info("[Retrieval] Vector search returned no results.")
        return []

    # ── Step 4: BM25 hybrid fusion ────────────────────────────────────────────
    if use_hybrid:
        # Build BM25 over the *filtered* candidate texts
        candidate_texts = [r["text"] for r in vector_results]
        bm25 = BM25().fit(candidate_texts)
        bm25_raw = dict(bm25.score(query, top_n=len(candidate_texts)))

        # Normalise BM25 scores to [0, 1]
        bm25_vals = list(bm25_raw.values()) or [0.0]
        bm25_max  = max(bm25_vals) if bm25_vals else 1.0

        for i, r in enumerate(vector_results):
            bm25_norm = bm25_raw.get(i, 0.0) / max(bm25_max, 1e-9)
            vector_score = r["score"]  # already cosine [0,1]
            r["score"] = (
                settings.VECTOR_WEIGHT  * vector_score
                + settings.BM25_WEIGHT  * bm25_norm
            )
            r["bm25_score"] = bm25_norm

        vector_results.sort(key=lambda x: x["score"], reverse=True)
        logger.debug("[Retrieval] BM25 hybrid fusion done.")

    # Trim to k before reranking (faster)
    candidates = vector_results[:k]

    # ── Step 5: cosine reranking ──────────────────────────────────────────────
    if use_rerank:
        candidates = _cosine_rerank(query_vec, candidates, store)

    final = candidates[:k]
    logger.info("[Retrieval] Returning %d chunks for query.", len(final))
    return final


# ── Context builder ────────────────────────────────────────────────────────────

def build_context(results: List[Dict], max_tokens: int = 3000) -> str:
    """
    Assemble an LLM-ready context block from retrieval results.
    Each chunk is labelled with its source, type, and page/section info.
    Truncates at max_tokens to stay within model context windows.
    """
    parts: List[str] = []
    total = 0

    for i, r in enumerate(results, start=1):
        source = r.get("source", "unknown")
        doc_type = r.get("type", "text")
        chunk_type = r.get("chunk_type", "content")
        section = r.get("section") or ""
        score = r.get("rerank_score", r.get("score", 0.0))
        text = r.get("text", "").strip()

        header = (
            f"[{i}] Source: {source} | Type: {doc_type}/{chunk_type}"
            + (f" | Section: {section}" if section else "")
            + f" | Score: {score:.4f}"
        )
        block = f"{header}\n{text}"
        block_tokens = len(block.split())

        if total + block_tokens > max_tokens:
            # Truncate last chunk to fit
            remaining = max_tokens - total
            block = " ".join(block.split()[:remaining]) + " …"
            parts.append(block)
            break

        parts.append(block)
        total += block_tokens

    return "\n\n---\n\n".join(parts)
