# syntax=docker/dockerfile:1

# ---- Build: install into a virtual environment ----
FROM python:3.12-slim AS build

WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md LICENSE ./
COPY aegis ./aegis

# Extras decide which model families the image can load, for example
#   docker build --build-arg EXTRAS=api .
# leaves out XGBoost, LightGBM and CatBoost.
ARG EXTRAS=api,tabular
RUN pip install --no-cache-dir ".[${EXTRAS}]"

# ---- Runtime ----
FROM python:3.12-slim

# OpenMP runtime needed by LightGBM and XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home aegis \
    && mkdir -p /models

COPY --from=build /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    WORKERS=1 \
    AEGIS_MODEL_PATH=/models/model.aegis \
    AEGIS_MODEL_DIR=/models

USER aegis
WORKDIR /tmp
EXPOSE 8000

# /ready fails until a model is loaded; /health only shows the process is up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/ready', timeout=4)"]

# Rolling metrics and model reloads are per process: scale with more
# containers rather than more workers.
CMD ["python", "-m", "aegis.api"]
