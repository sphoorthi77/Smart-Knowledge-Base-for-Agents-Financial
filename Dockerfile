FROM python:3.10-slim

# System dependencies for PDF OCR fallback (Tesseract + Poppler)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    poppler-utils \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    KB_DATA_DIR=/app/kb/data \
    PORT=7860

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY --chown=user:user kb/requirements.txt /app/kb/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/kb/requirements.txt

# Copy application code
COPY --chown=user:user kb/app /app/kb/app
COPY --chown=user:user kb/export_langfuse.py /app/kb/export_langfuse.py

# Prepare writable data & cache directories
RUN mkdir -p /app/kb/data /home/user/.cache/fastembed && \
    chown -R user:user /app /home/user/.cache

USER user
WORKDIR /app/kb

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
