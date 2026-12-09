FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY ui ./ui
COPY bench ./bench
COPY scripts ./scripts

RUN uv sync --no-dev

EXPOSE 8080

CMD ["uv", "run", "vllm-bench", "serve", "--host", "0.0.0.0", "--port", "8080", "--mode", "gateway"]
