# Serving image: FastAPI (port 8000) and Streamlit UI (port 8501) from the same image.
# Contains code + frozen artifacts only; no training data processing, no network calls at runtime.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY config.yaml ./
COPY src/ src/
COPY models/ models/
COPY reports/ reports/
COPY data/raw/SOURCE.md data/raw/SOURCE.md

EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
