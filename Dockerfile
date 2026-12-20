# syntax=docker/dockerfile:1.7
# Multi-stage build: dependencies are resolved from uv.lock in a builder image and the
# resulting virtualenv is copied into a slim runtime image. CPU-only torch wheels.

FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.7 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev
COPY src ./src
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 docrag
WORKDIR /app
COPY --from=builder --chown=docrag:docrag /app/.venv /app/.venv
COPY --chown=docrag:docrag src ./src
COPY --chown=docrag:docrag configs ./configs
COPY --chown=docrag:docrag frontend ./frontend
COPY --chown=docrag:docrag pyproject.toml README.md ./
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    DOCRAG_LOG_JSON=true \
    DOCRAG_DATA_DIR=/app/data \
    DOCRAG_RESULTS_DIR=/app/results \
    DOCRAG_MODELS_DIR=/app/models \
    HF_HOME=/app/models/hf
RUN mkdir -p /app/data /app/results /app/models && chown -R docrag:docrag /app
USER docrag
EXPOSE 8000
# /ready: 200 only once the pipeline is loaded (D70); /health is liveness and always answers
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=5 \
    CMD curl -fsS http://localhost:8000/ready || exit 1
CMD ["uvicorn", "docrag.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "20"]
