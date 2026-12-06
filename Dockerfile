# Research Navigator for Astronomy - web app (default) or API.
#
#   docker build -t astro-rag .
#   docker run --rm -p 8501:8501 --env-file .env -v ./data:/app/data -v ./chroma_db:/app/chroma_db astro-rag
#   docker run --rm -p 8000:8000 --env-file .env -v ./data:/app/data -v ./chroma_db:/app/chroma_db \
#       astro-rag uvicorn api:app --host 0.0.0.0 --port 8000
#
# `docker compose up` starts both (see docker-compose.yml).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models

WORKDIR /app

# CPU-only torch first: the default wheel bundles CUDA and makes the image several GB larger.
# For a GPU image, remove this line and use an NVIDIA CUDA base image instead.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# data/ (CSV, caches, feedback), chroma_db/ (the index) and /models (downloaded Hugging Face models)
# are mounted so they survive container restarts.
VOLUME ["/app/data", "/app/chroma_db", "/models"]
EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
