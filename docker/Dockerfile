# Multi-stage build for the FastAPI retrieval service (CPU).
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KMP_DUPLICATE_LIB_OK=TRUE

WORKDIR /app

# Install dependencies first for better layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install "."

# Non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# The serving bundle is expected under /app/artifacts/serving (mount it or bake it in).
ENV TWOTOWER_BUNDLE=/app/artifacts/serving

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "twotower.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
