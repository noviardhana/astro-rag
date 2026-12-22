<div align="center">

# 🔭 Research Navigator for Astronomy

![Data](https://img.shields.io/badge/Data-NASA_ADS-0B3D91?logo=nasa&logoColor=white)
![Vector DB](https://img.shields.io/badge/Vector_DB-ChromaDB-FF6F61)
![LLM](https://img.shields.io/badge/LLM-Gemini-8E75B2?logo=googlegemini&logoColor=white)
![UI](https://img.shields.io/badge/UI-Streamlit_/_Gradio-FF4B4B?logo=streamlit&logoColor=white)
![API](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)

</div>

RAG assistant for astronomy papers: **NASA ADS (1950–now) → ChromaDB → Gemini** answers with `[n]` citations.

- Hybrid search (semantic + BM25) + reranker
- Questions in Indonesian or English
- Pipeline, modules and evaluation details: [`ARCHITECTURE.md`](ARCHITECTURE.md)

---

<details>
<summary><b>📚 Table of contents</b></summary>

- [Setup](#-setup)
- [Run](#-run)
- [Key options](#-key-options-search--ask)
- [Gemini fallback models](#-gemini-fallback-models)
- [Evaluate](#-evaluate)
- [Deploy to Hugging Face Spaces](#-deploy-to-hugging-face-spaces)
- [Notes](#-notes)
- [Troubleshooting](#-troubleshooting)
- [License](#-license)

</details>

## ⚙️ Setup

**1. Create and activate venv**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**2. Install dependencies**

> NVIDIA GPU: install CUDA `torch` first, per pytorch.org.

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt   # tests only
```

**3. Configure:** create a file named `.env` in the project root:

```dotenv
# Required
NASA_ADS_API=your-nasa-ads-token
GEMINI_API_KEY=your-gemini-api-key

# Optional: remove the leading # and set a value to use
# MODEL_GEMINI=
# MODEL_GEMINI_FALLBACK=
# JUDGE_MODEL=
# EMBED_MODEL_NAME=
# RERANK_MODEL_NAME=
# LOG_LEVEL=
```

> Never commit `.env`: it contains your API keys.

<details>
<summary><b>Optional variable defaults</b></summary>

| Variable | Default |
|---|---|
| `MODEL_GEMINI` | `gemini-3.8-flash` |
| `MODEL_GEMINI_FALLBACK` | empty (no fallback) |
| `JUDGE_MODEL` | same as `MODEL_GEMINI` |
| `EMBED_MODEL_NAME` | `intfloat/multilingual-e5-small` |
| `RERANK_MODEL_NAME` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| `LOG_LEVEL` | `INFO` |

Changing `EMBED_MODEL_NAME` requires re-running `index`.

</details>

## 🚀 Run

### Build the index

**1. Collect data** (incremental, cached in `data/ads_cache/`)

```powershell
python main.py collect
```

**2. Index** (clean → chunk → embed → ChromaDB)

```powershell
python main.py index
```

> `index` rebuilds the collection. Once you use full text, add `--fulltext` when rebuilding.

**3. arXiv full text** *(optional)*

```powershell
python main.py fulltext --limit 200
python main.py index --update --fulltext
```

**4. Citation counts** *(optional, needed for `--min-citations` / `--citation-weight`)*

```powershell
python main.py citations
```

### Query

**Search** (no LLM)

```powershell
python main.py search "dark energy" -n 5 --topic cosmology --year-from 2010
```

**Ask**

```powershell
python main.py ask "What evidence supports dark matter?" -n 5 --year-from 2000
```

**Feedback** (summary of 👍/👎 from the web app)

```powershell
python main.py feedback
```

### Apps and API

| Interface | Command | URL |
|---|---|---|
| Streamlit | `streamlit run app.py` | http://localhost:8501 |
| Gradio | `python app_gradio.py` | http://localhost:7860 |
| REST API | `uvicorn api:app --port 8000` | http://localhost:8000/docs |
| Docker | `docker compose up --build` | app `:8501`, API `:8000` |

## 🎛️ Key options (`search` / `ask`)

| Option | Description |
|---|---|
| `-n N` | `search`: chunks shown (default 10); `ask`: source papers (default 5) |
| `--topic` | `cosmology`, `stellar_physics`, `solar_system`, `galactic_astronomy`, `high_energy` |
| `--year-from` / `--year-to` | Year range |
| `--min-citations N` | Hard citation cut-off |
| `--recency W` / `--citation-weight W` | Soft boosts (0 = off, ~0.3 = mild) |
| `--no-hybrid` / `--no-rerank` | Disable BM25 / reranker |
| `--bibtex FILE` (`ask`) | Export cited papers |

## 🔁 Gemini fallback models

If the default model (`MODEL_GEMINI`) fails, the models in `MODEL_GEMINI_FALLBACK` (comma-separated, in `.env`) are tried in order. Empty by default (no fallback).

```dotenv
MODEL_GEMINI_FALLBACK=gemini-3.5-flash-lite,gemini-3.1-flash-lite
```

- Applies to answers and follow-up rewriting.
- No fallback for the evaluation judge, or when you pick a different model.
- Streaming switches models only before the first text appears.

## 🧪 Evaluate

| Task | Command |
|---|---|
| Retrieval only (fast, no LLM) | `python main.py evaluate --mode retrieval` |
| Full (retrieval + answers + LLM judge) | `python main.py evaluate` |
| Run tests | `python -m pytest` |

Output: `data/evaluation_results*.csv` and `_summary.json`.

## ☁️ Deploy to Hugging Face Spaces

> **Warning:** Not verified on a live Space; storage is ephemeral.

1. Create a HF account and a write token.
2. Create a Space (Docker → Blank, or Gradio), CPU basic.
3. Add secrets: `GEMINI_API_KEY`, `NASA_ADS_API`, `APP_PASSWORD`.
4. *(Optional)* Also set `MODEL_GEMINI`, `MODEL_GEMINI_FALLBACK` (`.env` is not copied).
5. Build: `python deploy/make_space.py` (or `--sdk gradio`).
6. Upload: `hf upload YOUR_USER/YOUR_SPACE ./space . --repo-type=space`

## 📝 Notes

> **Security**
> - The API has no auth or rate limit; put it behind a reverse proxy.
> - Before `docker build`, make sure `.dockerignore` lists `.env` so API keys stay out of the image.

- Re-run `index` after upgrading (index schema v4).
- After re-indexing, click **Muat ulang koleksi** in the Streamlit sidebar.
- Don't run `index` while the app/API is serving.
- Live services (ADS `entdate`, BibTeX export, arXiv, Gemini streaming) were not tested live.

## 🔧 Troubleshooting

<details>
<summary><b>Show common problems</b></summary>

| Symptom | Fix |
|---|---|
| `Koleksi ... belum ada` | Run `index` |
| `Indeks ChromaDB tidak cocok` | Run `index` again |
| `... .csv tidak ada` | Run `collect` |
| `NASA_ADS_API tidak ditemukan` | Check `.env` |
| Reranker fails to load | Retry, or use `--no-rerank` |
| Citation counts all 0 | Run `citations` |
| Gemini 429 / 503 | Auto-retried 3×, then fallback models; wait, or raise `--delay` (`evaluate`) |
| Gemini model not found (404) | Set a current model in `MODEL_GEMINI` |
| Many arXiv errors | Raise `--delay`, use `--retry-failed` |

</details>

## 📜 License

See [`LICENSE`](LICENSE).
