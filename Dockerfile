# syntax=docker/dockerfile:1.7

# ── Stage 1: Build venv and pre-download ML models ────────────────
FROM python:3.11-slim AS builder

ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
ARG PRELOAD_MODELS=true

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf_cache

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.5,<3"

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

# Pre-download embedding and reranker weights so first container start is fast.
RUN mkdir -p /opt/hf_cache && \
    if [ "$PRELOAD_MODELS" = "true" ]; then \
        python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); \
CrossEncoder('${RERANKER_MODEL}')"; \
    fi

# ── Stage 2: Minimal non-root runtime image ───────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf_cache \
    HOME=/home/citewise \
    APP_MODE=ui \
    PORT=8501 \
    HOST=0.0.0.0 \
    CHROMA_DIR=/app/data/chroma \
    SQLITE_DB_PATH=/app/data/sqlite/citewise.db \
    BM25_INDEX_PATH=/app/data/sqlite/bm25_index.pkl \
    UPLOAD_DIR=/app/data/uploads

# OpenMP runtime needed by PyTorch CPU / DuckDB / vector libs.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# UID/GID 1000 matches Hugging Face Spaces Docker runtime expectations.
RUN groupadd --gid 1000 citewise && \
    useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin citewise

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=citewise:citewise /opt/hf_cache /opt/hf_cache

COPY --chown=citewise:citewise pyproject.toml README.md ./
COPY --chown=citewise:citewise src ./src
COPY --chown=citewise:citewise app ./app
COPY --chown=citewise:citewise data/samples ./data/samples
COPY --chown=citewise:citewise data/eval/golden_set.jsonl ./data/eval/golden_set.jsonl

# Pre-create writable mount points so named volumes inherit citewise ownership.
RUN mkdir -p /app/data/chroma /app/data/sqlite /app/data/uploads /app/data/eval/results && \
    chown -R citewise:citewise /app/data /home/citewise

USER citewise

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; \
mode = os.environ.get('APP_MODE', 'ui').lower(); \
port = os.environ.get('PORT', '8000' if mode == 'api' else '8501'); \
path = '/health' if mode == 'api' else '/_stcore/health'; \
urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=4)"

# Default launcher supports Compose, Hugging Face Spaces (PORT=7860, APP_MODE=ui),
# and Cloud Run (PORT=8080, APP_MODE=api or ui). Use exec so SIGTERM reaches PID 1.
CMD ["sh", "-c", "\
if [ \"${APP_MODE:-ui}\" = \"api\" ]; then \
    exec uvicorn citewise.api.main:app --host \"${HOST:-0.0.0.0}\" --port \"${PORT:-8000}\"; \
else \
    exec streamlit run app/streamlit_app.py \
        --server.address=\"${HOST:-0.0.0.0}\" \
        --server.port=\"${PORT:-8501}\" \
        --server.headless=true \
        --browser.gatherUsageStats=false; \
fi"]
