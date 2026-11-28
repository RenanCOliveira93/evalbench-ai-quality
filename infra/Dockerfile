# EvalBench API / worker / CLI image.
FROM docker.io/library/python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra all --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra all --no-editable

FROM docker.io/library/python:3.12-slim
RUN useradd --create-home --uid 10001 evalbench
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY config ./config
COPY data ./data
COPY rubrics ./rubrics
RUN mkdir -p /app/.evalbench /app/reports && chown -R evalbench /app/.evalbench /app/reports
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
USER evalbench
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1
CMD ["evalbench", "serve", "--host", "0.0.0.0", "--port", "8000"]
