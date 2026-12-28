FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    DEBUG=false \
    HEADLESS=true \
    DATABASE_URL=sqlite:////app/backend/data/bet261_prediction.db \
    MLFLOW_TRACKING_URI=file:///app/mlruns \
    MODEL_PKL_PATH=/app/models/model.pkl

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/requirements-mlops.txt ./backend/
RUN pip install --upgrade pip && pip install -r backend/requirements-mlops.txt

COPY params.yaml dvc.yaml ./
COPY mlops/ ./mlops/
COPY backend/ ./backend/
COPY models/ ./models/
COPY data/ ./data/

RUN mkdir -p /app/logs /app/reports /app/metrics /app/mlruns /app/data/processed /app/backend/data

WORKDIR /app/backend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
