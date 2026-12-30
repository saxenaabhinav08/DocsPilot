FROM ghcr.io/astral-sh/uv:0.13.6 AS uv

FROM python:3.11-slim

WORKDIR /app
COPY --from=uv /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md ./
COPY sources.yaml ./
COPY src ./src
ENV DOCSPILOT_REPOSITORY_ROOT=/app UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
RUN uv sync --locked --no-dev

EXPOSE 8000
CMD ["uvicorn", "docspilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

