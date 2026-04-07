"""
Central configuration for the Multi-Modal RAG system.
All tunable parameters live here so modules stay decoupled.
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # ── Paths ──────────────────────────────────────────────────────────────
    DATA_DIR: Path = Path("data")
    INDEX_DIR: Path = Path("index")
    LOG_DIR: Path = Path("logs")

    # ── Embedding ──────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "nomic-ai/nomic-embed-text-v1"
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DIM: int = 768          # nomic-embed-text output dim

    # ── Chunking ───────────────────────────────────────────────────────────
    SMALL_TOKEN_LIMIT: int = 500
    LARGE_TOKEN_LIMIT: int = 3000
    MEDIUM_CHUNK_SIZE: int = 400       # target tokens per chunk
    MEDIUM_CHUNK_OVERLAP: float = 0.12 # 12 % overlap
    SECTION_CHUNK_SIZE: int = 600
    SECTION_CHUNK_OVERLAP: float = 0.10

    # ── Retrieval ──────────────────────────────────────────────────────────
    TOP_K: int = 5
    BM25_WEIGHT: float = 0.3           # hybrid search blend
    VECTOR_WEIGHT: float = 0.7

    # ── OCR ────────────────────────────────────────────────────────────────
    TESSERACT_LANG: str = "eng"

    # ── API ────────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_RELOAD: bool = True

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure runtime directories exist
for _dir in (settings.DATA_DIR, settings.INDEX_DIR, settings.LOG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
