# syntax=docker/dockerfile:1

# ---- frontend build ----
FROM node:24-alpine AS frontend
WORKDIR /app/frontend
RUN npm install -g pnpm@12.23.0
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm run build

# ---- application ----
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

RUN adduser --disabled-password --gecos "" app

COPY pyproject.toml README.md ./
COPY src ./src
# Install XGBoost without its Linux GPU-only nccl dependency (~336 MB);
# CPU inference/training is all this app needs.
RUN pip install --upgrade pip && \
    pip install --no-deps xgboost==3.3.0 && \
    pip install -e ".[web]"

# LightGBM/XGBoost need the GNU OpenMP runtime, absent from the slim image.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY data ./data
COPY models ./models
COPY --from=frontend /app/frontend/dist ./frontend/dist

RUN test -f models/ufc_stacking_ensemble.pkl && \
    test -f models/ufc_stacking_ensemble_meta.pkl && \
    test -f data/fights.json && \
    test -f data/fighters_cache.json || \
    (echo "ERROR: faltan artefactos obligatorios (models/*.pkl o data/*.json)." >&2; \
     echo "Entrena el modelo y genera los datos antes de construir la imagen: ufc train" >&2; exit 1)
RUN chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/api/health', timeout=4)"

# El puerto sale de $PORT (Vercel lo setea; fallback 8000 definido arriba).
CMD ["ufc", "web", "--host", "0.0.0.0"]
