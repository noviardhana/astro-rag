# Architecture & Evaluation Details

Companion to `README.md`: pipeline, project structure, retrieval internals, and evaluation.

## Pipeline

```
collect (incremental)                   index (four stages in order)
┌──────────┐  ┌─────────────┐   ┌────────────┐  ┌──────────┐  ┌───────────┐  ┌────────┐
│ NASA ADS │→ │ per-window  │ → │ preprocess │→ │ chunking │→ │ embedding │→ │ Chroma │
│          │  │ cache → CSV │   │ (clean)    │  │          │  │ (E5, multi│  │ cosine │
└──────────┘  └─────────────┘   └────────────┘  └──────────┘  │  lingual) │  └───┬────┘
      │ fulltext (optional)           ▲                       └───────────┘      │
      └─► arXiv PDF → clean .txt ─────┘                                            │
                                                                                   ▼
ask / search                                                                       │
┌─────────────────────────────────────────────────────────────────────────────┐    │
│ question ─┬─► semantic (Chroma, topic+year filter) ─┐                        │◄───┘
│           └─► BM25 keywords (topic+year filter) ────┴─► RRF fusion           │
│              ─► reranker (cross-encoder) ─► recency / citation boost         │
│                                          ─► top-N papers ─► Gemini           │
│                                          ─► answer + sources (+ BibTeX)      │
└─────────────────────────────────────────────────────────────────────────────┘

evaluate:  retrieval metrics (no LLM)  +  answer quality (LLM judge)  +  citation check
```

## Project structure

- [ ] Entry points
  - `main.py`: CLI (`collect | fulltext | index | citations | search | ask | feedback | evaluate`)
  - `app.py`: Streamlit app
  - `app_gradio.py`: Gradio app (Hugging Face Gradio Spaces)
  - `api.py`: REST API (FastAPI)
- [ ] Deployment: `Dockerfile`, `docker-compose.yml`, `deploy/` (Hugging Face Space)
- [ ] Config & deps: `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, `.env.example`
- [ ] `eval/testset.jsonl`: 40 evaluation questions (30 English, 10 Indonesian)
- [ ] `tests/`: unit tests (no network, no model downloads)

### `astro_rag/` modules

| Group | Module | Role |
|---|---|---|
| Collect | `config.py` | paths, constants, ADS topics, lazy API clients |
| | `ads_client.py` | Stage 1: ADS per decade, incremental collect, arXiv id lookup |
| | `ads_cache.py` | per-(topic, year window) cache; skip / delta / fetch policy |
| | `fulltext.py` | optional arXiv PDF → clean text, cached, resumable |
| Index | `preprocessing.py` | Stage 2: clean text, combine title + abstract + keywords |
| | `chunking.py` | Stage 3: chunks + metadata (incl. `section`) |
| | `embedding.py` | Stage 4: multilingual SentenceTransformer (E5 prefixes) |
| | `vector_store.py` | Stage 5: ChromaDB (cosine), model/schema check |
| Retrieve | `search_types.py` | `SearchFilters` (topic, year, min citations), `Hit` |
| | `bm25.py` | own BM25 implementation |
| | `reranker.py` | cross-encoder reranker |
| | `retrieval.py` | Stage 6a: dense + BM25 → RRF → rerank → boosts |
| Answer | `llm.py` | Gemini wrapper (retries, JSON mode, streaming) |
| | `conversation.py` | rewrites follow-ups into standalone questions |
| | `rag.py` | Stage 6b: prompt → Gemini → `RagAnswer` + `Source` |
| Extras | `citation_counts.py` | ADS counts in `data/citation_counts.json` |
| | `bibtex.py` | BibTeX export via ADS |
| | `feedback.py` | 👍/👎 log (`data/feedback.jsonl`) |
| | `logging_setup.py` | central logging config |
| Evaluate | `testset.py` | load / validate test set |
| | `retrieval_eval.py` | hit@k, precision@k, nDCG@k, MRR, recall@k |
| | `judge.py` | LLM judge: faithfulness, answer relevancy |
| | `citations.py` | checks every `[n]` points to a provided paper |
| | `evaluation.py` | Stage 7: runs all, writes CSV / JSON |
| | `pipeline.py` | orchestrates collect / fulltext / index |

## Hybrid search & reranker

- [ ] **Semantic**: top 30 chunks from ChromaDB (multilingual embedding)
- [ ] **BM25**: top 30 chunks by keywords; catches specific terms (`TOI-700`, `Gaia`, `ΛCDM`) that semantic search misses
- [ ] **RRF fusion**: merges both rankings (Reciprocal Rank Fusion, no score normalization)
- [ ] **Reranker**: cross-encoder scores (question, chunk) pairs and re-sorts
- [ ] Topic and year filters are applied **inside** both searches, so results are never fewer than requested
- [ ] Years are stored as ints in metadata
- [ ] Prompt order: by relevance (`[1]` = most relevant) unless a boost is on
- [ ] BM25 matches exact words: for Indonesian questions it only helps with terms that stay English

## Recency & citation boosts

Optional, off by default (`apply_boosts` in `retrieval.py`), applied after the reranker:

```
final = relevance + recency_weight × recency + citation_weight × authority
```

- [ ] `relevance`: rerank score (RRF score if reranker is off), scaled 0..1 over candidates
- [ ] `recency`: `0.5 ^ (age / 10 years)`; this year = 1, 10 years old = 0.5, unknown = 0
- [ ] `authority`: `log(1 + citations)` relative to the most cited candidate
- [ ] Weight ~0.3: a much newer / more cited paper can overtake a slightly more relevant one
- [ ] Weight ~1.0: the boost dominates
- [ ] Effect depends on how spread out the candidates are
- [ ] Use `--min-citations` for a hard cut-off instead of a weight
- [ ] Half-life: `RECENCY_HALF_LIFE` in `config.py`
- [ ] Citation counts live outside the ADS cache (they change over time): `python main.py citations [--refresh]`
- [ ] Before running `citations`, every paper counts as 0

## Incremental collection

One JSON per (topic, year window) in `data/ads_cache/`:

| Window state | Action | ADS requests |
|---|---|---|
| closed (before current year) and cached | reuse | 0 |
| open (has current year) and cached | fetch only new papers (`entdate`) and merge | 1 per topic |
| not cached, corrupt, or fewer rows than requested | full fetch | 1 |

- [ ] First run: 40 requests (5 topics × 8 decades); repeat run: ~5
- [ ] If ADS rejects `entdate`, the window is refetched (no failure)
- [ ] `--refresh` ignores the cache
- [ ] New calendar year → last window gets a new key and is fetched once in full
- [ ] `index --update` embeds only `(bibcode, section)` pairs not yet in ChromaDB

## Full text (arXiv, optional)

- [ ] arXiv ids resolved via ADS (batches of 50) → `data/arxiv_ids.json`; papers without preprint are skipped
- [ ] PDF downloaded (3 s delay), extracted with PyMuPDF, cleaned (hyphenation, page numbers, references removed, max 60 000 chars)
- [ ] Cached per paper in `data/fulltext/` + `_status.json`; resumable, newest first
- [ ] Failed / empty papers retried only with `--retry-failed`
- [ ] Chunks: `section="fulltext"` (abstracts: `section="abstract"`) + `arxiv_id`
- [ ] Full text is 50–100× longer than an abstract: start with `--limit` and a year/topic filter
- [ ] Two-column layouts and equations extract imperfectly

## Evaluation

`python main.py evaluate` measures three things separately, so regressions can be traced to a component.

### 1. Retrieval (no LLM)

- [ ] Chunk hits collapsed to a ranked list of distinct papers, each labelled relevant or not
- [ ] Metrics: `hit@k`, `precision@k`, `nDCG@k`, `MRR` for k = 1, 3, 5, 10
- [ ] `recall@k` only when a question has explicit `relevant_bibcodes`

### 2. Answer quality (LLM judge)

- [ ] Gemini, temperature 0, JSON output
- [ ] **Faithfulness**: share of factual claims supported by the retrieved excerpts (judge sees what the generator saw)
- [ ] **Answer relevancy**: 1–5, rescaled to 0–1

### 3. Answer hygiene

- [ ] **Citation validity**: every `[n]` refers to a provided paper
- [ ] Embedding similarity to the gold answer (reference only)

### Outputs (from `--output`, default `data/evaluation_results.csv`)

| File | Content |
|---|---|
| `evaluation_results.csv` | answers, judge scores, unsupported claims, citation check |
| `evaluation_results_retrieval.csv` | per-question metrics + relevance string (e.g. `01101`) |
| `evaluation_results_summary.json` | overall and per-language means, status counts, run config |

- [ ] `abstained` (nothing retrieved) and `error` rows are excluded from means and counted separately
- [ ] A failed judge call gives an empty score, not 0

### Test set

`eval/testset.jsonl`: 40 questions, 8 per topic, 30 English, 10 Indonesian, one with a year filter.

```json
{"id": "q07", "language": "en", "topic": "cosmology", "question": "...", "gold_answer": "...",
 "relevance_terms": [["jwst", "james webb"], ["galax"]], "year_from": 2022}
```

- [ ] A paper is **relevant** if title + retrieved text contains at least one term from *every* group in `relevance_terms` (case-insensitive substring)
- [ ] Add `"relevant_bibcodes": [...]` for an exact gold set (also enables `recall@k`)

### Ablation

```powershell
python main.py evaluate --mode retrieval --no-hybrid --no-rerank --output data/eval_dense.csv
python main.py evaluate --mode retrieval --no-rerank             --output data/eval_hybrid.csv
python main.py evaluate --mode retrieval                         --output data/eval_full.csv
```

- [ ] Compare the three `_summary.json` files

### Limitations

- [ ] Keyword relevance is a proxy (deterministic and free, but not "best answer"); add `relevant_bibcodes` for key questions
- [ ] Relevance is judged on title + retrieved chunks, not the whole paper
- [ ] `nDCG@k` is computed within the retrieved pool: it measures ordering, not corpus coverage
- [ ] The LLM judge is not ground truth; if `JUDGE_MODEL` = answer model it favours its own style, so use a different, stronger model
- [ ] Gold answers are hand-written; embedding similarity measures closeness, not correctness
- [ ] A full `all` run makes ~3 Gemini calls per question (answer + 2 judge); watch rate limits (`--delay`, `--limit`)