FROM python:3.11-slim

# ── System deps: tesseract for OCR ────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Python deps ───────────────────────────────────────────────────────────────
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY multimodal_rag/ ./multimodal_rag/
COPY samples/        ./samples/
COPY .env.example    ./.env.example

# ── Runtime directories ───────────────────────────────────────────────────────
RUN mkdir -p data index logs

# ── Expose API port ───────────────────────────────────────────────────────────
EXPOSE 8000

# ── Start server ──────────────────────────────────────────────────────────────
CMD ["python", "-m", "multimodal_rag.main"]
