# Serving image: the web dashboard and the JSON API, both from one FastAPI process.
# Contains code + frozen artifacts only; no training data processing, no network calls at runtime.
# Listens on $PORT (Render and Cloud Run inject it; defaults to 8000 locally). The entry point is the
# gateway (src/api/gateway.py): it opens the port at once and loads the real app in the background.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY config.yaml ./
COPY src/ src/
COPY models/ models/
COPY reports/ reports/
COPY data/raw/SOURCE.md data/raw/SOURCE.md
RUN python -m compileall -q src   # PYTHONDONTWRITEBYTECODE would recompile on every start

# Run as an unprivileged user: the app only reads files, so it needs no write access.
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn src.api.gateway:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
