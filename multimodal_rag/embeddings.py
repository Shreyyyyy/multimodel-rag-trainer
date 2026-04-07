"""
Embedding Module
================
Wraps HuggingFace / sentence-transformers for the nomic-embed-text model.

Design decisions:
  • Lazy model loading – the encoder is initialised on first use so that
    the FastAPI process can start without waiting for the model download.
  • L2-normalised embeddings  (unit-sphere) for cosine similarity to work
    correctly with a FAISS IndexFlatIP (inner product ≡ cosine when normalised).
  • Batch processing – encode() accepts a list of strings and calls the
    model in batches of EMBEDDING_BATCH_SIZE to avoid OOM on large corpora.
  • task_type prefix – nomic-embed-text requires a task-type prefix
    ("search_document: " for passages, "search_query: " for queries).
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional

from multimodal_rag.config import settings
from multimodal_rag.logger import logger

# ── Model singleton ───────────────────────────────────────────────────────────

_encoder = None   # lazy initialisation


def _get_encoder():
    global _encoder
    if _encoder is not None:
        return _encoder

    logger.info("[Embedder] Loading model '%s' …", settings.EMBEDDING_MODEL)
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _encoder = SentenceTransformer(
            settings.EMBEDDING_MODEL,
            trust_remote_code=True,   # nomic-embed-text needs this
        )
        logger.info("[Embedder] Model loaded via sentence-transformers.")
    except ImportError:
        # Fallback: raw HuggingFace transformers (slower, but always available)
        logger.warning(
            "[Embedder] sentence-transformers not found; falling back to transformers."
        )
        _encoder = _TransformersEncoder(settings.EMBEDDING_MODEL)

    return _encoder


# ── Fallback encoder using raw transformers ───────────────────────────────────

class _TransformersEncoder:
    """
    Minimal mean-pool encoder using HuggingFace transformers.
    Used only when sentence-transformers is unavailable.
    """

    def __init__(self, model_name: str):
        from transformers import AutoTokenizer, AutoModel  # type: ignore
        import torch  # type: ignore
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.eval()
        self._torch = torch
        logger.info("[Embedder/_TransformersEncoder] Ready.")

    def encode(
        self,
        sentences: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        **_,
    ) -> np.ndarray:
        import torch  # type: ignore

        all_embeddings = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=8192,
                return_tensors="pt",
            )
            with torch.no_grad():
                out = self.model(**encoded)
            # Mean pooling over token dimension
            attention_mask = encoded["attention_mask"]
            token_embs = out.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(token_embs.size()).float()
            emb = (token_embs * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)
            all_embeddings.append(emb.numpy())

        result = np.vstack(all_embeddings).astype(np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / np.clip(norms, 1e-9, None)
        return result


# ── Public API ────────────────────────────────────────────────────────────────

def embed_texts(
    texts: List[str],
    task: str = "document",   # "document" | "query"
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """
    Embed a list of strings.

    Parameters
    ----------
    texts     : list of plain text strings
    task      : "document" for corpus chunks, "query" for user queries
    batch_size: override EMBEDDING_BATCH_SIZE from config

    Returns
    -------
    np.ndarray of shape (len(texts), EMBEDDING_DIM), float32, L2-normalised
    """
    if not texts:
        return np.empty((0, settings.EMBEDDING_DIM), dtype=np.float32)

    batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
    prefix = "search_document: " if task == "document" else "search_query: "
    prefixed = [prefix + t for t in texts]

    encoder = _get_encoder()

    logger.debug(
        "[Embedder] Embedding %d texts in batches of %d (task=%s)",
        len(texts), batch_size, task,
    )

    embeddings: np.ndarray = encoder.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Ensure shape and dtype consistency
    embeddings = np.array(embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    logger.debug("[Embedder] Output shape: %s", embeddings.shape)
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """Convenience wrapper for single-query embedding."""
    return embed_texts([query], task="query")[0]
