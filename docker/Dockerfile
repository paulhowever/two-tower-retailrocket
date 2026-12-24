# FastAPI retrieval service (CPU). Build from the repository root: make docker-build
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH

WORKDIR /app
RUN pip install --no-cache-dir uv && useradd --create-home appuser

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-cache --no-editable

USER appuser

# Mount the directory written by scripts/export_serving.py here.
ENV TWOTOWER_BUNDLE=/app/artifacts/serving

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "twotower.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
