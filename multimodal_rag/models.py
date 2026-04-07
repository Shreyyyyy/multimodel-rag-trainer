"""
Data models shared across the entire RAG pipeline.
Using dataclasses (stdlib) to stay lightweight.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
import uuid


# ── Document classification labels ────────────────────────────────────────────
DOC_TYPES = ("text", "table", "image")
DOC_SIZES = ("small", "medium", "large")
CHUNK_TYPES = ("content", "summary", "section_summary")


@dataclass
class DocumentChunk:
    """Atomic unit stored in the vector index."""
    text: str                                # text to embed & retrieve
    doc_id: str
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: str = "text"                        # text | table | image
    doc_size: str = "medium"                  # small | medium | large
    source: str = ""                          # original filename / path
    section: Optional[str] = None            # heading / table name
    subtype: Optional[str] = None            # e.g. "chart", "scanned"
    chunk_type: str = "content"              # content | summary | section_summary
    page_number: Optional[int] = None
    row_index: Optional[int] = None          # for table rows

    # Versioning / audit (set by pipeline)
    uploaded_at: Optional[float] = None
    version: Optional[int] = None

    def to_metadata(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "type": self.type,
            "doc_size": self.doc_size,
            "source": self.source,
            "section": self.section,
            "subtype": self.subtype,
            "chunk_type": self.chunk_type,
            "page_number": self.page_number,
            "row_index": self.row_index,
            "uploaded_at": self.uploaded_at,
            "version": self.version,
        }


@dataclass
class IngestedDocument:
    """Intermediate representation after loading & before chunking."""
    doc_id: str
    source: str
    raw_type: str              # "pdf" | "txt" | "docx" | "csv" | "xlsx" | "image"
    content: str               # full extracted text (or "" for pure images)
    images: List[bytes] = field(default_factory=list)   # PIL-loadable bytes
    tables: List[list] = field(default_factory=list)    # list of 2-D lists
    token_count: int = 0
    classified_type: str = "text"   # text | table | image
    classified_size: str = "medium" # small | medium | large
