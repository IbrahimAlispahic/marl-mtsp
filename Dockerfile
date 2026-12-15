# One image: Vite build of the frontend served by the FastAPI backend on :8000.
FROM node:22-slim AS web
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY backend/pyproject.toml backend/
COPY backend/marl_mtsp backend/marl_mtsp
COPY backend/api backend/api
# CPU-only torch first (the default PyPI wheel on x86 pulls in CUDA, several GB)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ./backend
COPY backend/configs backend/configs
COPY models models
COPY runs runs
COPY --from=web /app/frontend/dist frontend/dist
WORKDIR /app/backend
EXPOSE 8000
# Railway (and similar hosts) inject PORT; default 8000 for docker compose
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips=*"]
