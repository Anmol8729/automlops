FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install minimal system dependencies (libgomp1 for xgboost/sklearn OpenMP, curl for healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN success=0 && \
    for attempt in 1 2 3 4 5; do \
      if pip install --cache-dir /tmp/pip-cache --default-timeout=60 --retries 10 -r /app/requirements.txt; then \
        success=1; \
        break; \
      fi; \
      echo "pip install attempt $attempt failed, retrying..." >&2; \
      sleep 2; \
    done && \
    rm -rf /tmp/pip-cache && \
    test "$success" -eq 1

COPY backend /app/backend

RUN mkdir -p /app/data /app/data/raw /app/state /app/mlruns

EXPOSE 8000

CMD ["uvicorn", "backend.pipeline.main:app", "--host", "0.0.0.0", "--port", "8000"]
