"""Konfigurasi dan logging."""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from dotenv import load_dotenv
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()  # fallback: .env in the working directory

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
DATA_DIR       = PROJECT_ROOT / "data"
DATASET_PATH   = DATA_DIR / "astronomy_dataset.csv"
EVAL_PATH      = DATA_DIR / "evaluation_results.csv"
EVAL_SET_PATH  = PROJECT_ROOT / "eval" / "testset.jsonl"
CHROMA_DIR     = PROJECT_ROOT / "chroma_db"
ADS_CACHE_DIR  = DATA_DIR / "ads_cache"          # one JSON file per (topic, year window)
ARXIV_IDS_PATH = DATA_DIR / "arxiv_ids.json"     # bibcode -> arXiv id ("" = no preprint)
FULLTEXT_DIR   = DATA_DIR / "fulltext"           # one cleaned .txt per paper + _status.json
CITATIONS_PATH = DATA_DIR / "citation_counts.json"   # bibcode -> citation count (refreshed by `citations`)
FEEDBACK_PATH  = DATA_DIR / "feedback.jsonl"     # thumbs up / down log written by the web app and API

# ─────────────────────────────────────────────
# NASA ADS
# ─────────────────────────────────────────────
ADS_SEARCH_URL  = "https://api.adsabs.harvard.edu/v1/search/query"
ADS_FIELDS      = "bibcode,author,pub,title,year,keyword,abstract"
ADS_START_YEAR  = 1950                      # earliest year
ADS_END_YEAR    = datetime.now().year       # always the current year (automatic)
ADS_YEAR_STEP   = 10                        # width of each year window (a decade)
ADS_MAX_ROWS    = 2000                      # hard ADS limit per request
ADS_MAX_RETRIES = 3
RETRY_STATUS    = (429, 500, 502, 503, 504)
ROWS_PER_PERIOD = 125                       # papers per topic per window (8 decades ~ 1000/topic)
REQUEST_DELAY   = 1.0                       # seconds between ADS requests (rate limit)
LIST_COLUMNS    = ("author", "title", "keyword")   # list-valued ADS fields
REQUIRED_COLS   = ("bibcode", "abstract")          # rows without these are dropped
ADS_ID_BATCH    = 50                        # bibcodes per request when resolving arXiv ids
ADS_EXPORT_URL  = "https://api.adsabs.harvard.edu/v1/export/bibtex"
ADS_EXPORT_BATCH = 100                      # bibcodes per BibTeX export request
ADS_CACHE_SCHEMA = 1                        # bump when the window-cache file format changes

ASTRONOMY_TOPICS: dict[str, str] = {
    "cosmology": (
        '"cosmology" OR "dark matter" OR "dark energy" OR "cosmic microwave background" '
        'OR "large scale structure" OR "galaxy cluster" OR "baryon acoustic oscillations" '
        'OR "gravitational lensing" OR "reionization" OR "cosmic web" OR "redshift survey" '
        'OR "AGN feedback" OR "galaxy merger" OR "supermassive black hole"'
    ),
    "stellar_physics": (
        '"stellar evolution" OR "stellar structure" OR "star formation" OR "supernova" '
        'OR "novae" OR "white dwarf" OR "neutron star" OR "stellar winds" '
        'OR "magnetic field" OR "variable stars" OR "binary stars" OR "stellar nucleosynthesis" '
        'OR "massive stars" OR "Hertzsprung-Russell diagram"'
    ),
    "solar_system": (
        '"solar system" OR "sun" OR "heliosphere" OR "solar wind" OR "solar flare" '
        'OR "coronal mass ejection" OR "magnetosphere" OR "planets" OR "moons" '
        'OR "asteroids" OR "comets" OR "Kuiper Belt" OR "planetary atmospheres" '
        'OR "exoplanets" OR "planetary formation" OR "space weather"'
    ),
    "galactic_astronomy": (
        '"Milky Way" OR "galactic structure" OR "galactic dynamics" OR "interstellar medium" '
        'OR "star clusters" OR "molecular clouds" OR "star-forming regions" '
        'OR "spiral arms" OR "galactic halo" OR "chemical evolution" '
        'OR "stellar populations" OR "Gaia mission"'
    ),
    "high_energy": (
        '"X-ray astronomy" OR "gamma-ray" OR "black hole" OR "neutron star" '
        'OR "pulsar" OR "magnetar" OR "accretion disk" OR "relativistic jets" '
        'OR "supernova remnant" OR "cosmic ray" OR "compact object" OR "gravitational wave" '
        'OR "multi-messenger astronomy" OR "high-energy astrophysics"'
    ),
}

# ─────────────────────────────────────────────
# arXiv full text (optional)
# ─────────────────────────────────────────────
ARXIV_PDF_URL      = "https://arxiv.org/pdf/{arxiv_id}"
ARXIV_DELAY        = 3.0                    # seconds between downloads (arXiv asks for polite crawling)
ARXIV_TIMEOUT      = 60
FULLTEXT_MAX_CHARS = 60_000                 # cap per paper, keeps the index size manageable
FULLTEXT_MIN_CHARS = 2_000                  # shorter extractions are treated as failed (scanned / broken PDF)

# ─────────────────────────────────────────────
# Chunking / Embedding / Vector store
# ─────────────────────────────────────────────
CHUNK_SIZE       = 900
CHUNK_OVERLAP    = 150
MIN_CONTENT_LEN  = 100                      # shorter content is dropped
# MULTILINGUAL embedding model (Indonesian <-> English). Override with the EMBED_MODEL_NAME env var,
# e.g. "BAAI/bge-m3" (more accurate, much larger). Changing the model REQUIRES re-running `python main.py index`.
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME") or "intfloat/multilingual-e5-small"
EMBED_BATCH_SIZE = 64
COLLECTION_NAME  = "astro_paper"
INDEX_VERSION    = "4"                      # bump when the index schema changes (v3: `section`, `arxiv_id`, new chunk ids; v4: `citation_count`)

# ─────────────────────────────────────────────
# Retrieval: hybrid search + reranker
# ─────────────────────────────────────────────
# Multilingual cross-encoder (mMARCO, covers Indonesian). A more accurate but heavier alternative:
# "BAAI/bge-reranker-v2-m3".  Override with the RERANK_MODEL_NAME env var.
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME") or "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DENSE_CANDIDATES  = 30                      # candidate chunks from semantic search
BM25_CANDIDATES   = 30                      # candidate chunks from BM25 (keywords)
FUSED_CANDIDATES  = 30                      # candidates after RRF fusion -> fed to the reranker
RRF_K             = 60                      # Reciprocal Rank Fusion constant
MAX_CHUNKS_PER_PAPER = 3                    # max chunks per paper in the prompt context
RECENCY_HALF_LIFE = 10                      # years; a paper this much older gets half the recency score
HISTORY_TURNS    = 3                        # previous turns used to rewrite a follow-up question

# ─────────────────────────────────────────────
# LLM (Gemini)
# ─────────────────────────────────────────────
GEMINI_MODEL = os.getenv("MODEL_GEMINI") or "gemini-3.8-flash"
# Model used as the evaluation judge (faithfulness / answer relevance). Defaults to the answer model,
# but a different (ideally stronger) model reduces self-preference bias.
JUDGE_MODEL  = os.getenv("JUDGE_MODEL") or GEMINI_MODEL
GEMINI_FALLBACKS = tuple(m.strip() for m in os.getenv("MODEL_GEMINI_FALLBACK", "").split(",") if m.strip())


def get_ads_token() -> str:
    token = os.getenv("NASA_ADS_API")
    if not token:
        raise EnvironmentError("NASA_ADS_API tidak ditemukan. Isi file .env (lihat .env.example).")
    return token


@lru_cache(maxsize=1)
def get_device() -> str:
    """'cuda' if available, otherwise 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_gemini_client():
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY tidak ditemukan. Isi file .env (lihat .env.example).")
    return genai.Client(api_key=api_key)


# ===== logging_setup ==================================================
# Logging configuration shared by the CLI, the Streamlit app and the API.
#
# Library modules only call `logging.getLogger(__name__)`; this module attaches one stream handler to
# the `astro_rag` logger. The format is the bare message, so console output looks the same as before
# (the messages already carry their own emoji). Set `LOG_LEVEL` (DEBUG, INFO, WARNING, ...) to change the
# verbosity; the default is INFO.
LOGGER_NAME = "astro_rag"
_FORMAT = "%(message)s"


def setup_logging(level: int | str | None = None, stream=None) -> logging.Logger:
    """Configure the `astro_rag` logger once (safe to call repeatedly) and return it."""
    logger = logging.getLogger(LOGGER_NAME)
    level = level or os.getenv("LOG_LEVEL", "INFO")
    logger.setLevel(level.upper() if isinstance(level, str) else level)
    if not any(getattr(h, "_astro_rag", False) for h in logger.handlers):
        handler = logging.StreamHandler(stream or sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._astro_rag = True           # marker so repeated calls do not add duplicate handlers
        logger.addHandler(handler)
        logger.propagate = False
    return logger