FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/baseline.joblib \
    THRESHOLD_PATH=/app/metrics/train.json

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/models /app/metrics \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser api.py .
COPY --chown=appuser:appuser src ./src

USER appuser

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
