<div align="center">

# 🏗️ Architecture & Evaluation Details

![Retrieval](https://img.shields.io/badge/Retrieval-BM25_+_Dense_+_Rerank-0A66C2)
![Embedding](https://img.shields.io/badge/Embedding-E5_multilingual-2ea44f)
![Test set](https://img.shields.io/badge/Test_set-40_questions-6f42c1)

</div>

Companion to [`README.md`](README.md): pipeline, project structure, retrieval internals, and evaluation.

---

<details>
<summary><b>📚 Table of contents</b></summary>

- [Pipeline](#-pipeline)
- [Project structure](#-project-structure)
- [Hybrid search & reranker](#-hybrid-search--reranker)
- [Recency & citation boosts](#-recency--citation-boosts)
- [Incremental collection](#-incremental-collection)
- [Full text](#-full-text-arxiv-optional)
- [Evaluation](#-evaluation)

</details>

## 🔀 Pipeline

### Collect and index

```mermaid
flowchart LR
    ADS[NASA ADS] --> CACHE["per-window cache → CSV"]
    ADS -. "fulltext (optional)" .-> PDF["arXiv PDF → clean .txt"]
    CACHE --> PRE["preprocess (clean)"]
    PDF --> PRE
    PRE --> CHUNK[chunking]
    CHUNK --> EMB["embedding (E5, multilingual)"]
    EMB --> DB[("Chroma (cosine)")]
```

Collection is incremental; indexing runs its four stages in order.

### Ask / search

```mermaid
flowchart TD
    Q[question] --> SEM["semantic (Chroma, topic + year filter)"]
    Q --> BM["BM25 keywords (topic + year filter)"]
    SEM --> RRF[RRF fusion]
    BM --> RRF
    RRF --> RR["reranker (cross-encoder)"]
    RR --> BOOST["recency / citation boost"]
    BOOST --> TOP[top-N papers]
    TOP --> GEM[Gemini]
    GEM --> ANS["answer + sources (+ BibTeX)"]
```

### Evaluate

Retrieval metrics (no LLM) + answer quality (LLM judge) + citation check.

## 📁 Project structure

### Entry points and files

| Path | Role |
|---|---|
| `main.py` | CLI (`collect \| fulltext \| index \| citations \| search \| ask \| feedback \| evaluate`) |
| `app.py` | Streamlit app |
| `app_gradio.py` | Gradio app (Hugging Face Gradio Spaces) |
| `api.py` | REST API (FastAPI) |
| `Dockerfile`, `docker-compose.yml`, `deploy/` | Deployment (`deploy/`: Hugging Face Space) |
| `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, `.env.example` | Config and dependencies |
| `eval/testset.jsonl` | 40 evaluation questions (30 English, 10 Indonesian) |
| `tests/` | Unit tests (no network, no model downloads) |

### `astro_rag/` modules

<details>
<summary><b>Show module list</b></summary>

| Group | Module | Role |
|---|---|---|
| Config | `config.py` | Paths, constants, ADS topics, model names, lazy API clients, logging setup |
| Collect | `ads.py` | Stage 1: ADS per decade, incremental cache, arXiv id lookup, citation counts, BibTeX export |
| | `fulltext.py` | Optional arXiv PDF → clean text, cached, resumable |
| Index | `indexing.py` | Stages 2–5: cleaning, chunking, embedding (E5), ChromaDB with model/schema check |
| Retrieve | `search_types.py` | `SearchFilters`, `Hit`, `to_int` |
| | `retrieval.py` | Stage 6a: dense + BM25 → RRF → rerank → boosts |
| Answer | `llm.py` | Gemini wrapper (retries, fallback models, JSON mode, streaming) |
| | `rag.py` | Stage 6b: follow-up rewriting, prompt → Gemini, `[n]` citation check |
| Evaluate | `testset.py` | Load / validate test set |
| | `evaluation.py` | Stage 7: retrieval metrics, LLM judge, writes CSV / JSON |
| Other | `pipeline.py` | Orchestrates collect / fulltext / index / citations |
| | `feedback.py` | 👍/👎 log (`data/feedback.jsonl`) |

</details>

## 🔍 Hybrid search & reranker

| Stage | Behavior |
|---|---|
| **Semantic** | Top 30 chunks from ChromaDB (multilingual embedding) |
| **BM25** | Top 30 chunks by keywords; catches specific terms (`TOI-700`, `Gaia`, `ΛCDM`) that semantic search misses |
| **RRF fusion** | Merges both rankings (Reciprocal Rank Fusion, no score normalization) |
| **Reranker** | Cross-encoder scores (question, chunk) pairs and re-sorts |

- Topic, year and min-citations filters are applied **inside** both searches, so results are never fewer than requested.
- Years are stored as ints in metadata.
- Prompt order: by relevance (`[1]` = most relevant) unless a boost is on.
- BM25 matches exact words: for Indonesian questions it only helps with terms that stay English.

## 📈 Recency & citation boosts

Optional, off by default (`apply_boosts` in `retrieval.py`), applied after the reranker:

```text
final = relevance + recency_weight × recency + citation_weight × authority
```

| Term | Definition |
|---|---|
| `relevance` | Rerank score (RRF score if reranker is off), scaled 0..1 over candidates |
| `recency` | `0.5 ^ (age / 10 years)`; this year = 1, 10 years old = 0.5, unknown = 0 |
| `authority` | `log(1 + citations)` relative to the most cited candidate |

- Weight ~0.3: a much newer / more cited paper can overtake a slightly more relevant one.
- Weight ~1.0: the boost dominates.
- Effect depends on how spread out the candidates are.
- Use `--min-citations` for a hard cut-off instead of a weight.
- Half-life: `RECENCY_HALF_LIFE` in `config.py`.
- Citation counts live outside the ADS cache (they change over time): `python main.py citations [--refresh]`
- Before running `citations`, every paper counts as 0.

## 📥 Incremental collection

One JSON per (topic, year window) in `data/ads_cache/`:

| Window state | Action | ADS requests |
|---|---|---|
| Closed (before current year) and cached | Reuse | 0 |
| Open (has current year) and cached | Fetch only new papers (`entdate`) and merge | 1 per topic |
| Not cached, corrupt, or fewer rows than requested | Full fetch | 1 |

- First run: 40 requests (5 topics × 8 decades); repeat run: ~5.
- If ADS rejects `entdate`, the window is refetched (no failure).
- `--refresh` ignores the cache.
- New calendar year → last window gets a new key and is fetched once in full.
- `index --update` embeds only `(bibcode, section)` pairs not yet in ChromaDB.

## 📄 Full text (arXiv, optional)

1. arXiv ids are resolved via ADS (batches of 50) → `data/arxiv_ids.json`; papers without a preprint are skipped.
2. PDF is downloaded (3 s delay) and extracted with PyMuPDF.
3. Text is cleaned (hyphenation, page numbers, references removed, max 60 000 chars).

- Cached per paper in `data/fulltext/` + `_status.json`; resumable, newest first.
- Failed / empty papers are retried only with `--retry-failed`.
- Chunks: `section="fulltext"` (abstracts: `section="abstract"`) + `arxiv_id`.
- Full text is 50–100× longer than an abstract: start with `--limit` and a year/topic filter.
- Two-column layouts and equations extract imperfectly.

## 🧪 Evaluation

`python main.py evaluate` measures three things separately, so regressions can be traced to a component.

### 1. Retrieval (no LLM)

- Chunk hits are collapsed to a ranked list of distinct papers, each labelled relevant or not.
- Metrics: `hit@k`, `precision@k`, `nDCG@k`, `MRR` for k = 1, 3, 5, 10.
- `recall@k` only when a question has explicit `relevant_bibcodes`.

### 2. Answer quality (LLM judge)

- Gemini, temperature 0, JSON output.
- **Faithfulness:** share of factual claims supported by the retrieved excerpts (judge sees what the generator saw).
- **Answer relevancy:** 1–5, rescaled to 0–1.
- The judge never switches to a fallback model, so all scores come from `JUDGE_MODEL`.

### 3. Answer hygiene

- **Citation validity:** every `[n]` refers to a provided paper.
- Embedding similarity to the gold answer (reference only).

### Outputs

Named from `--output` (default `data/evaluation_results.csv`):

| File | Content |
|---|---|
| `evaluation_results.csv` | Answers, judge scores, unsupported claims, citation check |
| `evaluation_results_retrieval.csv` | Per-question metrics + relevance string (e.g. `01101`) |
| `evaluation_results_summary.json` | Overall and per-language means, status counts, run config |

- `abstained` (nothing retrieved) and `error` rows are excluded from means and counted separately.
- A failed judge call gives an empty score, not 0.

### Test set

`eval/testset.jsonl`: 40 questions, 8 per topic, 30 English, 10 Indonesian, one with a year filter.

```json
{"id": "q07", "language": "en", "topic": "cosmology", "question": "...", "gold_answer": "...",
 "relevance_terms": [["jwst", "james webb"], ["galax"]], "year_from": 2022}
```

- A paper is **relevant** if title + retrieved text contains at least one term from *every* group in `relevance_terms` (case-insensitive substring).
- Add `"relevant_bibcodes": [...]` for an exact gold set (also enables `recall@k`).

### Ablation

```powershell
python main.py evaluate --mode retrieval --no-hybrid --no-rerank --output data/eval_dense.csv
python main.py evaluate --mode retrieval --no-rerank             --output data/eval_hybrid.csv
python main.py evaluate --mode retrieval                         --output data/eval_full.csv
```

Compare the three `_summary.json` files.

### Limitations

<details>
<summary><b>Show limitations</b></summary>

- Keyword relevance is a proxy (deterministic and free, but not "best answer"); add `relevant_bibcodes` for key questions.
- Relevance is judged on title + retrieved chunks, not the whole paper.
- `nDCG@k` is computed within the retrieved pool: it measures ordering, not corpus coverage.
- The LLM judge is not ground truth; if `JUDGE_MODEL` = answer model it favours its own style, so use a different, stronger model.
- Gold answers are hand-written; embedding similarity measures closeness, not correctness.
- A full `all` run makes ~3 Gemini calls per question (answer + 2 judge); watch rate limits (`--delay`, `--limit`).

</details>
