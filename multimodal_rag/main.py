"""
Entry point: python -m multimodal_rag  or  uvicorn multimodal_rag.main:app
"""
import uvicorn
from multimodal_rag.config import settings
from multimodal_rag.api import app  # noqa: F401 – re-exported for uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "multimodal_rag.api:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD,
        log_level="info",
    )
