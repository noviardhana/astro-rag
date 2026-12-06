# Hugging Face Space (Docker SDK). Built by deploy/make_space.py; do not build this from the project root.
FROM python:3.11-slim

# HF runs Docker Spaces as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR $HOME/app

# CPU-only torch (the default wheel bundles CUDA and is several GB larger)
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user astro_rag astro_rag
COPY --chown=user eval eval
COPY --chown=user app.py .

# Download the models at build time so the Space starts fast after every restart
RUN python -c "from astro_rag import config as c; \
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer(c.EMBED_MODEL_NAME); CrossEncoder(c.RERANK_MODEL_NAME)"

COPY --chown=user chroma_db chroma_db

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", "--server.headless=true"]
