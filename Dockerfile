# CPU-only research demo for the exported final CARP LogReg model.
# Build:  docker build -t carp-demo .
# Run:    docker run --rm -p 8000:8000 carp-demo
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# LightGBM's shared library needs libgomp; the API itself uses only the
# exported pure-Python LogReg arithmetic.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.lock ./
RUN pip install -r requirements.lock

COPY api ./api
COPY src ./src
COPY configs ./configs
COPY site/model_params.json ./site/model_params.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
