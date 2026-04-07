"""
Chunking Module
===============
Implements the three chunking strategies described in the spec:

TEXT DOCUMENTS
--------------
  small  (<500 tokens)  → one chunk, no splitting
  medium (500-3000)     → semantic sliding window (300-600 tokens, 10-15% overlap)
  large  (>3000)        → hierarchical: doc summary + section summaries + content chunks

TABLE DOCUMENTS
---------------
  • Converts every data row to a descriptive prose sentence.
  • Generates a table-level summary chunk.
  • Both are stored as separate DocumentChunks.

IMAGE DOCUMENTS
---------------
  • OCR text is chunked the same way as a small/medium text document.
  • A caption placeholder is stored as a summary chunk.
  • Basic chart-detection heuristic: if many numeric lines, emit a
    "structured-data" chunk with extracted key-value pairs.

All chunkers return List[DocumentChunk] with full metadata.
"""

from __future__ import annotations

import re
import uuid
from typing import List, Optional

try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
    import io
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

from multimodal_rag.models import DocumentChunk, IngestedDocument
from multimodal_rag.config import settings
from multimodal_rag.logger import logger

# ── Tokenisation helpers ──────────────────────────────────────────────────────

def _tokens(text: str) -> List[str]:
    """Whitespace-based token list (fast, no model dependency)."""
    return text.split()


def _token_count(text: str) -> int:
    return len(_tokens(text))


def _words_to_text(words: List[str]) -> str:
    return " ".join(words)


# ── Section detection (for large text docs) ───────────────────────────────────

_HEADING_RE = re.compile(
    r"^(#{1,6}\s.+|[A-Z][A-Z\s]{3,}:?\s*$|\d+\.\s+[A-Z].+)",
    re.MULTILINE,
)


def _split_into_sections(text: str) -> List[tuple[Optional[str], str]]:
    """
    Detect markdown-style headings or ALL-CAPS headings and split text.
    Returns list of (heading, body) tuples.
    """
    positions = [m.start() for m in _HEADING_RE.finditer(text)]
    if not positions:
        return [(None, text)]

    sections: List[tuple[Optional[str], str]] = []
    for i, start in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(text)
        block = text[start:end].strip()
        lines = block.splitlines()
        heading = lines[0].strip() if lines else None
        body = "\n".join(lines[1:]).strip()
        if body:
            sections.append((heading, body))

    # prepend any content before the first heading
    preamble = text[: positions[0]].strip()
    if preamble:
        sections.insert(0, (None, preamble))

    return sections


# ── Sliding window chunker ────────────────────────────────────────────────────

def _sliding_window_chunks(
    text: str,
    chunk_size: int,
    overlap_ratio: float,
) -> List[str]:
    """
    Splits `text` into overlapping windows of `chunk_size` tokens.
    Tries to break on sentence boundaries ('. ') when possible.
    """
    words = _tokens(text)
    stride = max(1, int(chunk_size * (1 - overlap_ratio)))
    chunks: List[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text = _words_to_text(chunk_words)

        # Attempt to snap boundary to nearest sentence end
        if end < len(words):
            # look backwards up to 15 words for a period
            snap_text = chunk_text
            for back in range(min(15, len(chunk_words) - 1)):
                candidate = _words_to_text(chunk_words[: len(chunk_words) - back])
                if candidate.rstrip().endswith("."):
                    snap_text = candidate
                    break
            chunk_text = snap_text

        chunks.append(chunk_text.strip())
        start += stride
        if end == len(words):
            break

    return [c for c in chunks if c]


# ── Summarisation placeholder ─────────────────────────────────────────────────

def _generate_summary(text: str, label: str = "Document") -> str:
    """
    Lightweight extractive summary: first + last sentence of each paragraph.
    Replace with an LLM call in production.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: List[str] = []
    for para in paragraphs[:5]:   # cap at 5 paragraphs
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        if sents:
            sentences.append(sents[0])
            if len(sents) > 1:
                sentences.append(sents[-1])

    summary_body = " ".join(sentences[:8])
    return f"[{label} Summary] {summary_body}" if summary_body else f"[{label} Summary] (no extractable summary)"


# ── TEXT CHUNKER ──────────────────────────────────────────────────────────────

def chunk_text_document(doc: IngestedDocument) -> List[DocumentChunk]:
    """Dispatch to the appropriate text chunking strategy."""
    size = doc.classified_size
    logger.debug("[Chunker/Text] doc_id=%s  size=%s", doc.doc_id, size)

    if size == "small":
        return _chunk_text_small(doc)
    elif size == "medium":
        return _chunk_text_medium(doc)
    else:
        return _chunk_text_large(doc)


def _make_chunk(
    doc: IngestedDocument,
    text: str,
    chunk_type: str = "content",
    section: Optional[str] = None,
    subtype: Optional[str] = None,
) -> DocumentChunk:
    return DocumentChunk(
        text=text,
        doc_id=doc.doc_id,
        type=doc.classified_type,
        doc_size=doc.classified_size,
        source=doc.source,
        section=section,
        subtype=subtype,
        chunk_type=chunk_type,
    )


def _chunk_text_small(doc: IngestedDocument) -> List[DocumentChunk]:
    """Store the entire document as a single content chunk."""
    logger.info("[Chunker/Text/small] 1 chunk for doc_id=%s", doc.doc_id)
    return [_make_chunk(doc, doc.content, chunk_type="content")]


def _chunk_text_medium(doc: IngestedDocument) -> List[DocumentChunk]:
    """Sliding window with 300-600 token windows and 10-15% overlap."""
    raw_chunks = _sliding_window_chunks(
        doc.content,
        chunk_size=settings.MEDIUM_CHUNK_SIZE,
        overlap_ratio=settings.MEDIUM_CHUNK_OVERLAP,
    )
    chunks = [_make_chunk(doc, t, chunk_type="content") for t in raw_chunks]
    logger.info(
        "[Chunker/Text/medium] %d content chunks for doc_id=%s", len(chunks), doc.doc_id
    )
    return chunks


def _chunk_text_large(doc: IngestedDocument) -> List[DocumentChunk]:
    """
    Hierarchical chunking:
      1. Document-level summary chunk
      2. For each section:
         a. Section-level summary chunk
         b. Sliding-window content chunks from section body
    """
    chunks: List[DocumentChunk] = []

    # 1. Document summary
    doc_summary = _generate_summary(doc.content, label="Document")
    chunks.append(_make_chunk(doc, doc_summary, chunk_type="summary"))
    logger.debug("[Chunker/Text/large] doc summary generated")

    # 2. Section-by-section processing
    sections = _split_into_sections(doc.content)
    logger.info(
        "[Chunker/Text/large] %d sections detected for doc_id=%s",
        len(sections), doc.doc_id,
    )

    for heading, body in sections:
        if not body.strip():
            continue

        # Section summary
        sec_summary = _generate_summary(body, label=heading or "Section")
        chunks.append(
            _make_chunk(doc, sec_summary, chunk_type="section_summary", section=heading)
        )

        # Content chunks from section
        sec_chunks = _sliding_window_chunks(
            body,
            chunk_size=settings.SECTION_CHUNK_SIZE,
            overlap_ratio=settings.SECTION_CHUNK_OVERLAP,
        )
        for sc in sec_chunks:
            chunks.append(_make_chunk(doc, sc, chunk_type="content", section=heading))

    logger.info(
        "[Chunker/Text/large] total %d chunks for doc_id=%s", len(chunks), doc.doc_id
    )
    return chunks


# ── TABLE CHUNKER ─────────────────────────────────────────────────────────────

def chunk_table_document(doc: IngestedDocument) -> List[DocumentChunk]:
    """
    For each 2-D table in doc.tables:
      • Row 0 is treated as the header.
      • Each data row → prose sentence: "col1: val1, col2: val2, ..."
      • One table-level summary chunk is also produced.
    """
    chunks: List[DocumentChunk] = []

    for tbl_idx, table in enumerate(doc.tables):
        if not table or len(table) < 2:
            continue

        # Normalise header (handle None / numeric column names)
        header = [str(h).strip() if h is not None else f"col{i}"
                  for i, h in enumerate(table[0])]
        section_label = f"Table-{tbl_idx + 1}"

        row_texts: List[str] = []
        for row_idx, row in enumerate(table[1:], start=1):
            # Build "col: val" pairs, skip empty cells
            pairs = []
            for col, val in zip(header, row):
                val_str = str(val).strip() if val is not None else ""
                if val_str and val_str.lower() not in ("nan", "none", ""):
                    pairs.append(f"{col}: {val_str}")
            if not pairs:
                continue
            row_text = ", ".join(pairs)
            row_texts.append(row_text)
            chunks.append(
                DocumentChunk(
                    text=row_text,
                    doc_id=doc.doc_id,
                    type="table",
                    doc_size=doc.classified_size,
                    source=doc.source,
                    section=section_label,
                    chunk_type="content",
                    row_index=row_idx,
                )
            )

        # Table-level summary
        col_list = ", ".join(header)
        summary_text = (
            f"[Table Summary — {section_label}] "
            f"Columns: {col_list}. "
            f"Total rows: {len(table) - 1}. "
            f"Sample values: {'; '.join(row_texts[:3])}."
        )
        chunks.append(
            DocumentChunk(
                text=summary_text,
                doc_id=doc.doc_id,
                type="table",
                doc_size=doc.classified_size,
                source=doc.source,
                section=section_label,
                chunk_type="summary",
            )
        )
        logger.info(
            "[Chunker/Table] %s: %d row chunks + 1 summary", section_label, len(table) - 1
        )

    logger.info(
        "[Chunker/Table] total %d chunks for doc_id=%s", len(chunks), doc.doc_id
    )
    return chunks


# ── IMAGE CHUNKER ─────────────────────────────────────────────────────────────

_CHART_HEURISTIC_RE = re.compile(
    r"\b(\d[\d,\.]+)\s*(%|USD|EUR|GBP|units?|items?|sales?|revenue|growth|rate|ratio)\b",
    re.IGNORECASE,
)


def _is_chart_like(text: str) -> bool:
    """Simple heuristic: if ≥3 numeric+unit matches → probably a chart."""
    return len(_CHART_HEURISTIC_RE.findall(text)) >= 3


def _extract_chart_data(text: str) -> str:
    """Pull out key numeric facts into a structured string."""
    matches = _CHART_HEURISTIC_RE.findall(text)
    facts = [f"{val} {unit}" for val, unit in matches]
    return "Extracted chart data: " + "; ".join(facts[:20])


def chunk_image_document(doc: IngestedDocument) -> List[DocumentChunk]:
    """
    Process each raw image in doc.images via OCR, then:
      • Chunk OCR text with the text chunker (treat as small/medium).
      • Emit a caption/summary placeholder chunk.
      • If chart-like, emit a structured-data chunk.
    """
    chunks: List[DocumentChunk] = []

    # If doc already has OCR content (e.g. image file ingested directly)
    sources = [(None, doc.content)] if doc.content else []

    # Also process any embedded image bytes (e.g. from PDF pages)
    if HAS_OCR:
        for img_idx, img_bytes in enumerate(doc.images):
            try:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                ocr_text = pytesseract.image_to_string(img, lang=settings.TESSERACT_LANG)
                sources.append((img_idx, ocr_text.strip()))
            except Exception as exc:
                logger.warning("[Chunker/Image] OCR failed for image %d: %s", img_idx, exc)

    for img_idx, ocr_text in sources:
        section_label = f"Image-{img_idx}" if img_idx is not None else "Image-main"

        if not ocr_text:
            # No OCR output → at minimum store a placeholder caption
            caption = (
                f"[Image Caption — {section_label}] "
                "No text extracted. Possible diagram or photo."
            )
            chunks.append(
                DocumentChunk(
                    text=caption,
                    doc_id=doc.doc_id,
                    type="image",
                    doc_size=doc.classified_size,
                    source=doc.source,
                    section=section_label,
                    chunk_type="summary",
                    subtype="diagram",
                )
            )
            continue

        # OCR text chunks (treat as a fresh small/medium text document)
        tok_count = _token_count(ocr_text)
        if tok_count < settings.SMALL_TOKEN_LIMIT:
            ocr_chunks = [ocr_text]
        else:
            ocr_chunks = _sliding_window_chunks(
                ocr_text,
                chunk_size=settings.MEDIUM_CHUNK_SIZE,
                overlap_ratio=settings.MEDIUM_CHUNK_OVERLAP,
            )

        subtype = "scanned"
        for oc in ocr_chunks:
            chunks.append(
                DocumentChunk(
                    text=oc,
                    doc_id=doc.doc_id,
                    type="image",
                    doc_size=doc.classified_size,
                    source=doc.source,
                    section=section_label,
                    chunk_type="content",
                    subtype=subtype,
                )
            )

        # Caption / summary chunk
        caption = (
            f"[Image Caption — {section_label}] "
            f"OCR-extracted content ({tok_count} tokens). "
            + _generate_summary(ocr_text, label=section_label)
        )
        chunks.append(
            DocumentChunk(
                text=caption,
                doc_id=doc.doc_id,
                type="image",
                doc_size=doc.classified_size,
                source=doc.source,
                section=section_label,
                chunk_type="summary",
                subtype=subtype,
            )
        )

        # Chart detection
        if _is_chart_like(ocr_text):
            structured = _extract_chart_data(ocr_text)
            chunks.append(
                DocumentChunk(
                    text=structured,
                    doc_id=doc.doc_id,
                    type="image",
                    doc_size=doc.classified_size,
                    source=doc.source,
                    section=section_label,
                    chunk_type="content",
                    subtype="chart",
                )
            )
            logger.debug("[Chunker/Image] Chart data extracted for %s", section_label)

    # Fallback: if no sources were processed at all (no content, no image bytes)
    # emit a single placeholder caption so the caller always gets ≥1 chunk.
    if not chunks:
        chunks.append(
            DocumentChunk(
                text="[Image Caption — Image-main] No text or image data extracted. Possible blank or unsupported image.",
                doc_id=doc.doc_id,
                type="image",
                doc_size=doc.classified_size,
                source=doc.source,
                section="Image-main",
                chunk_type="summary",
                subtype="diagram",
            )
        )

    logger.info(
        "[Chunker/Image] total %d chunks for doc_id=%s", len(chunks), doc.doc_id
    )
    return chunks


# ── Public dispatcher ─────────────────────────────────────────────────────────

def chunk_document(doc: IngestedDocument) -> List[DocumentChunk]:
    """
    Route an IngestedDocument to the correct chunking strategy.
    Logs the decision for debuggability.
    """
    logger.info(
        "[Chunker] Routing doc_id=%s  classified_type=%s  classified_size=%s",
        doc.doc_id, doc.classified_type, doc.classified_size,
    )

    if doc.classified_type == "table":
        return chunk_table_document(doc)
    elif doc.classified_type == "image":
        return chunk_image_document(doc)
    else:
        return chunk_text_document(doc)
