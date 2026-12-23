FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GATEWAY_DB=/data/gateway.sqlite3

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# The cache, the keys and the request log live in one SQLite file; keep it on a volume.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown app /data
USER app
VOLUME ["/data"]

EXPOSE 8000
# Pass the upstream key at runtime: docker run --env-file .env -v gw-data:/data -p 8000:8000 llm-gateway
CMD ["llm-gateway", "serve", "--host", "0.0.0.0", "--port", "8000"]
