"""
Structured logging configuration.
All modules import the logger from here for consistent formatting.
"""
import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from multimodal_rag.config import settings


def _build_logger(name: str = "multimodal_rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on reload
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Console handler (INFO+)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # Rotating file handler (DEBUG+)
    log_path: Path = settings.LOG_DIR / "rag.log"
    fh = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


logger = _build_logger()
