# syntax=docker/dockerfile:1
#   docker build -t tipp .
#   docker run --rm -v "$PWD/config:/config:ro" tipp
#
# Or with Docker Compose: see compose.yaml.

ARG PYTHON=3.15

FROM python:${PYTHON}-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM python:${PYTHON}-slim
RUN useradd --system --uid 10001 --no-create-home tipp
COPY --from=build /app/.venv /app/.venv
COPY config/pipeline.yaml /config/pipeline.yaml
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
USER tipp
ENTRYPOINT ["tipp"]
CMD ["run", "/config/pipeline.yaml"]
