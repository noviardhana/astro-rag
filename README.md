# Research Navigator for Astronomy

RAG assistant for astronomy papers: NASA ADS (1950–now) → ChromaDB → Gemini answers with `[n]` citations.
Hybrid search (semantic + BM25) + reranker. Questions in Indonesian or English.

## Setup

- Create and activate venv
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
- Install dependencies
  ```powershell
  python -m pip install -r requirements.txt
  python -m pip install -r requirements-dev.txt   # tests only
  ```
- (NVIDIA GPU) install CUDA `torch` first, per pytorch.org
- Copy `.env.example` to `.env` and fill in:
  - `NASA_ADS_API` (required)
  - `GEMINI_API_KEY` (required)
  - `MODEL_GEMINI`, `JUDGE_MODEL`, `EMBED_MODEL_NAME`, `RERANK_MODEL_NAME` (optional)
- Never commit `.env` (it is in `.gitignore`)

## Run

- Collect data (incremental, cached in `data/ads_cache/`)
  ```powershell
  python main.py collect
  ```
- Index (clean → chunk → embed → ChromaDB)
  ```powershell
  python main.py index
  ```
- (Optional) arXiv full text
  ```powershell
  python main.py fulltext --limit 200
  python main.py index --update --fulltext
  ```
- (Optional) citation counts, needed for `--min-citations` / `--citation-weight`
  ```powershell
  python main.py citations
  ```
- Search (no LLM)
  ```powershell
  python main.py search "dark energy" -n 5 --topic cosmology --year-from 2010
  ```
- Ask
  ```powershell
  python main.py ask "What evidence supports dark matter?" -n 5 --year-from 2000
  ```
- Feedback summary (👍/👎 collected by the web app): `python main.py feedback`
- Web app (Streamlit): `streamlit run app.py` → http://localhost:8501
- Web app (Gradio): `python app_gradio.py` → http://localhost:7860
- REST API: `uvicorn api:app --port 8000` → http://localhost:8000/docs
- Docker: `docker compose up --build` (app :8501, API :8000)

## Key options (`search` / `ask`)

- `--topic`: `cosmology`, `stellar_physics`, `solar_system`, `galactic_astronomy`, `high_energy`
- `--year-from` / `--year-to`: year range
- `--min-citations N`: hard citation cut-off
- `--recency W` / `--citation-weight W`: soft boosts (0 = off, ~0.3 = mild)
- `--no-hybrid` / `--no-rerank`: disable BM25 / reranker
- `--bibtex FILE` (`ask`): export cited papers

## Evaluate

- Retrieval only (fast, no LLM): `python main.py evaluate --mode retrieval`
- Full (retrieval + answers + LLM judge): `python main.py evaluate`
- Output in `data/evaluation_results*.csv` and `_summary.json`
- Run tests: `python -m pytest`

## Deploy to Hugging Face Spaces

- Create a HF account and a write token
- Create a Space (Docker → Blank, or Gradio), CPU basic
- Add secrets: `GEMINI_API_KEY`, `NASA_ADS_API`, `APP_PASSWORD`
- Build: `python deploy/make_space.py` (or `--sdk gradio`)
- Upload: `hf upload YOUR_USER/YOUR_SPACE ./space . --repo-type=space`
- If `chroma_db` is empty, the Streamlit app first tries to download a prebuilt index from the HF dataset `noviardhana/astro-rag-chroma`, then falls back to re-indexing from the CSV. If that dataset is private, also add the secret `HF_TOKEN`
- Not verified on a live Space; storage is ephemeral

## Notes

- Re-run `index` after upgrading (index schema v4)
- After re-indexing, click **Muat ulang koleksi** in the Streamlit sidebar
- Don't run `index` while the app/API is serving
- The API has no auth or rate limit; put it behind a reverse proxy
- Live services (ADS `entdate`, BibTeX export, arXiv, Gemini streaming) were not tested live

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Koleksi ... belum ada` | run `index` |
| `Indeks ChromaDB tidak cocok` | run `index` again |
| `... .csv tidak ada` | run `collect` |
| `NASA_ADS_API tidak ditemukan` | check `.env` |
| Reranker fails to load | retry, or use `--no-rerank` |
| Citation counts all 0 | run `citations` |
| Gemini 429 / 503 | auto-retried 3×; wait, or raise `--delay` |
| Many arXiv errors | raise `--delay`, use `--retry-failed` |