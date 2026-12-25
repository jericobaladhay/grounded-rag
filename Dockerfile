FROM python:3.12-slim

# Install uv from its official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Then copy the code and the demo documents
COPY src ./src
COPY data/docs ./data/docs
RUN uv sync --frozen --no-dev

# Run as a non-root user
RUN useradd --create-home appuser && mkdir -p data/index && chown -R appuser data
USER appuser

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Build the search index on first start (needs Ollama), then serve the app
CMD ["sh", "-c", "[ -f data/index/vectors.npy ] || grounded-rag index; uvicorn grounded_rag.api:app --host 0.0.0.0 --port 8000"]