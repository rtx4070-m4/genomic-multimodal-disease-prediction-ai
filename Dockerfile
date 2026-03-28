# ============================================================
# Multimodal Genomic-Clinical AI — Multi-Stage Dockerfile
# ============================================================
# Stage 1: Builder — installs all dependencies
# Stage 2: API runtime — lean FastAPI image
# Stage 3: Dashboard runtime — Streamlit image
# ============================================================

# ─────────────────────────────────────────────────────────────
# Stage 1: builder
# ─────────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /build

# System dependencies for scientific Python stack + OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        gfortran \
        libopenblas-dev \
        liblapack-dev \
        libhdf5-dev \
        libgl1-mesa-glx \
        libglib2.0-0 \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install wheel
RUN pip install --upgrade pip setuptools wheel

COPY requirements.txt .

# Install Python dependencies into a prefix directory
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt

# ─────────────────────────────────────────────────────────────
# Stage 2: API (FastAPI + Uvicorn)
# ─────────────────────────────────────────────────────────────
FROM python:3.10-slim AS api

LABEL maintainer="genomic-ai-team"
LABEL description="Multimodal Genomic-Clinical AI — FastAPI Inference Server"
LABEL version="1.0.0"

WORKDIR /app

# Runtime system libraries only
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libgl1-mesa-glx \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy project source
COPY preprocessing/ ./preprocessing/
COPY models/        ./models/
COPY training/      ./training/
COPY evaluation/    ./evaluation/
COPY api/           ./api/
COPY scripts/       ./scripts/

# Create runtime directories
RUN mkdir -p /app/checkpoints /app/results /app/data/genomics /app/data/ehr /app/data/imaging

# Non-root user for security
RUN useradd -m -u 1001 appuser && chown -R appuser:appuser /app
USER appuser

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    MODEL_DIR=/app/checkpoints \
    RESULTS_DIR=/app/results \
    LOG_LEVEL=info

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.fastapi_server:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]

# ─────────────────────────────────────────────────────────────
# Stage 3: Dashboard (Streamlit)
# ─────────────────────────────────────────────────────────────
FROM python:3.10-slim AS dashboard

LABEL description="Multimodal Genomic-Clinical AI — Streamlit Dashboard"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libgl1-mesa-glx \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

COPY dashboard/ ./dashboard/

RUN mkdir -p /app/.streamlit
RUN echo '[server]\nheadless = true\naddress = "0.0.0.0"\nport = 8501\nenableCORS = false\n' \
    > /app/.streamlit/config.toml

RUN useradd -m -u 1001 appuser && chown -R appuser:appuser /app
USER appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    API_URL=http://api:8000

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
