FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgdal-dev gcc g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Dependencias adicionales para API + Redis + Prometheus
RUN pip install --no-cache-dir \
    fastapi==0.109.0 \
    uvicorn[standard]==0.27.0 \
    pydantic==2.5.3 \
    redis==5.0.1 \
    prometheus-client==0.19.0 \
    prometheus-fastapi-instrumentator==6.1.0

COPY src/ ./src/
COPY config/ ./config/
COPY api/ ./api/
COPY optimization/ ./optimization/
COPY pyproject.toml .

RUN pip install --no-cache-dir -e .

VOLUME ["/app/models", "/app/data"]

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/api/v1/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "2"]
