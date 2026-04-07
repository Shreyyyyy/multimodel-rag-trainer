"""
Document Ingestion & Classification Module
==========================================
Responsibilities:
  1. Accept a file path and detect its MIME / extension type.
  2. Extract raw content (text, tables, images) from the file.
  3. Classify the document:
       - type  : text | table | image
       - size  : small | medium | large (by token count)
  4. Return an IngestedDocument ready for the chunking pipeline.

Supported formats: PDF, TXT, DOCX, CSV, XLSX, PNG/JPG/TIFF/BMP
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Optional

# Third-party (optional, guarded)
try:
    import pdfplumber  # type: ignore
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    import docx  # python-docx  # type: ignore
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import pandas as pd  # type: ignore
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

from multimodal_rag.models import IngestedDocument
from multimodal_rag.config import settings
from multimodal_rag.logger import logger

# Simple whitespace tokeniser used only for size classification
def _count_tokens(text: str) -> int:
    """Approximate token count via whitespace split (no model needed here)."""
    return len(text.split())


# ── Format-specific extractors ────────────────────────────────────────────────

def _extract_txt(path: Path) -> tuple[str, list, list]:
    """Returns (content, tables=[], images=[])."""
    content = path.read_text(encoding="utf-8", errors="replace")
    return content.strip(), [], []


def _extract_pdf(path: Path) -> tuple[str, list, list]:
    """
    Extract text and tables from PDF using pdfplumber.
    Images are extracted as PIL Image bytes for later OCR.
    """
    if not HAS_PDFPLUMBER:
        raise ImportError("pdfplumber is required for PDF ingestion.")

    texts: list[str] = []
    tables: list[list] = []
    image_bytes_list: list[bytes] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # ── Text ──────────────────────────────────────────────────────
            page_text = page.extract_text() or ""
            if page_text.strip():
                texts.append(page_text)

            # ── Tables ────────────────────────────────────────────────────
            for tbl in page.extract_tables():
                if tbl:
                    tables.append(tbl)

            # ── Images (rasterise the page) ───────────────────────────────
            try:
                pil_img = page.to_image(resolution=150).original
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                image_bytes_list.append(buf.getvalue())
            except Exception as exc:
                logger.debug("Could not rasterise PDF page: %s", exc)

    content = "\n\n".join(texts)
    return content, tables, image_bytes_list


def _extract_docx(path: Path) -> tuple[str, list, list]:
    if not HAS_DOCX:
        raise ImportError("python-docx is required for DOCX ingestion.")

    doc = docx.Document(str(path))
    paragraphs: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
    tables: list[list] = []
    for tbl in doc.tables:
        rows = [[cell.text for cell in row.cells] for row in tbl.rows]
        tables.append(rows)

    content = "\n\n".join(paragraphs)
    return content, tables, []


def _extract_csv(path: Path) -> tuple[str, list, list]:
    if not HAS_PANDAS:
        raise ImportError("pandas is required for CSV ingestion.")
    df = pd.read_csv(path)
    # Keep first 10 k rows to prevent runaway ingestion
    df = df.head(10_000)
    rows = [df.columns.tolist()] + df.values.tolist()
    # Minimal prose summary for size classification
    summary = f"Table with {len(df)} rows and {len(df.columns)} columns. Columns: {', '.join(df.columns)}."
    return summary, [rows], []


def _extract_xlsx(path: Path) -> tuple[str, list, list]:
    if not HAS_PANDAS:
        raise ImportError("pandas is required for Excel ingestion.")

    all_rows: list[list] = []
    summaries: list[str] = []
    xl = pd.ExcelFile(path)
    for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name).head(10_000)
        rows = [df.columns.tolist()] + df.values.tolist()
        all_rows.append(rows)
        summaries.append(
            f"Sheet '{sheet_name}': {len(df)} rows, columns: {', '.join(str(c) for c in df.columns)}."
        )
    content = "\n".join(summaries)
    return content, all_rows, []


def _extract_image(path: Path) -> tuple[str, list, list]:
    """
    Load image file and perform OCR to extract text content.
    Returns OCR text as content; the raw image bytes are returned in images list.
    """
    if not HAS_OCR:
        raise ImportError("pytesseract and Pillow are required for image ingestion.")

    img = Image.open(path).convert("RGB")
    ocr_text = pytesseract.image_to_string(img, lang=settings.TESSERACT_LANG)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return ocr_text.strip(), [], [buf.getvalue()]


# ── Classification ─────────────────────────────────────────────────────────────

def _classify_type(ext: str, tables: list, images: list, content: str) -> str:
    """
    Rule-based primary-type classification:
      - Spreadsheet/CSV → table
      - Image file → image
      - Has tables but minimal prose → table
      - Default → text
    """
    if ext in (".csv", ".xlsx", ".xls"):
        return "table"
    if ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif"):
        return "image"
    # PDF / DOCX: prefer table if more table data than prose
    if tables and (not content or _count_tokens(content) < 100):
        return "table"
    return "text"


def _classify_size(token_count: int) -> str:
    if token_count < settings.SMALL_TOKEN_LIMIT:
        return "small"
    if token_count <= settings.LARGE_TOKEN_LIMIT:
        return "medium"
    return "large"


# ── Public API ────────────────────────────────────────────────────────────────

_EXTRACTOR_MAP = {
    ".txt":  _extract_txt,
    ".pdf":  _extract_pdf,
    ".docx": _extract_docx,
    ".doc":  _extract_docx,
    ".csv":  _extract_csv,
    ".xlsx": _extract_xlsx,
    ".xls":  _extract_xlsx,
    ".png":  _extract_image,
    ".jpg":  _extract_image,
    ".jpeg": _extract_image,
    ".tiff": _extract_image,
    ".bmp":  _extract_image,
    ".gif":  _extract_image,
}


def ingest_file(
    path: str | Path,
    doc_id: Optional[str] = None,
    *,
    allow_unknown_extensions: bool = False,
) -> IngestedDocument:
    """
    Main ingestion entry point. Handles PDF, DOCX, CSV, XLSX, and various images.

    By default, unknown extensions raise ValueError (safer, predictable behavior).
    Set allow_unknown_extensions=True to attempt a generic text fallback.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    doc_id = doc_id or str(uuid.uuid4())
    logger.info("[Ingest] Processing '%s' (doc_id=%s)", path.name, doc_id)

    # ── Try specialized extractors first ──────────────────────────────────────
    if ext in _EXTRACTOR_MAP:
        extractor = _EXTRACTOR_MAP[ext]
        try:
            content, tables, images = extractor(path)
        except Exception as e:
            logger.error("[Ingest] Extractor %s failed: %s", ext, e)
            # if specialized fails, try generic text fallback
            content, tables, images = _extract_txt(path)
    else:
        if not allow_unknown_extensions:
            raise ValueError(f"Unsupported file type: {ext}")
        # ── Unknown extension fallback: Try reading as text ───────────────────
        logger.warning("[Ingest] Unrecognized extension '%s'. Attempting text fallback.", ext)
        try:
            content, tables, images = _extract_txt(path)
        except Exception:
            raise ValueError(f"Unsupported and unreadable file type: {ext}")

    token_count = _count_tokens(content)
    classified_type = _classify_type(ext, tables, images, content)
    classified_size = _classify_size(token_count)

    logger.info(
        "[Ingest] '%s' → type=%s  size=%s  tokens=%d  tables=%d  images=%d",
        path.name, classified_type, classified_size, token_count,
        len(tables), len(images),
    )

    return IngestedDocument(
        doc_id=doc_id,
        source=str(path),
        raw_type=ext.lstrip(".") or "txt",
        content=content,
        images=images,
        tables=tables,
        token_count=token_count,
        classified_type=classified_type,
        classified_size=classified_size,
    )
