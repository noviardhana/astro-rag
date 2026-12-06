"""HTTP API (FastAPI) so other applications can use the RAG pipeline.

Run (from the project folder, venv active):
    uvicorn api:app --port 8000          # interactive docs at http://localhost:8000/docs

Endpoints: GET /health, GET /topics, POST /search, POST /ask, POST /bibtex, POST /feedback.
Prerequisite: `python main.py index` has been run. The collection and models are loaded on first use.
"""
from __future__ import annotations

import logging
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from astro_rag import config as cfg
from astro_rag.citations import check_citations
from astro_rag.logging_setup import setup_logging
from astro_rag.search_types import SearchFilters

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Request / response models
# ─────────────────────────────────────────────
class RetrievalOptions(BaseModel):
    """Filters and ranking options shared by /search and /ask."""
    topic: str | None = Field(None, description=f"one of: {', '.join(cfg.ASTRONOMY_TOPICS)}")
    year_from: int | None = None
    year_to: int | None = None
    min_citations: int | None = Field(None, ge=0, description="needs `python main.py citations` + `index`")
    hybrid: bool = True
    rerank: bool = True
    recency_weight: float = Field(0.0, ge=0, description="0 = off; ~0.3 favours recent papers")
    citation_weight: float = Field(0.0, ge=0, description="0 = off; ~0.3 favours highly cited papers")


class SearchRequest(RetrievalOptions):
    query: str = Field(..., min_length=1)
    n_results: int = Field(10, ge=1, le=50, description="number of chunks returned")


class Turn(BaseModel):
    question: str
    answer: str


class AskRequest(RetrievalOptions):
    question: str = Field(..., min_length=1)
    n_results: int = Field(5, ge=1, le=10, description="number of distinct reference papers")
    model: str | None = Field(None, description=f"Gemini model (default {cfg.GEMINI_MODEL})")
    history: list[Turn] = Field(default_factory=list,
                                description="previous turns; a follow-up question is rewritten before retrieval")


class BibtexRequest(BaseModel):
    bibcodes: list[str] = Field(..., min_length=1, max_length=500)


class FeedbackRequest(BaseModel):
    rating: str = Field(..., pattern="^(up|down)$")
    question: str = Field(..., min_length=1)
    answer: str = ""
    sources: list[str] = Field(default_factory=list, description="bibcodes shown with the answer")
    comment: str = ""


# ─────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────
def create_app(
    get_collection: Callable[[], object] | None = None,
    ask_fn: Callable[..., object] | None = None,
    search_fn: Callable[..., list] | None = None,
    bibtex_fn: Callable[[str, list[str]], str] | None = None,
    feedback_path=None,
) -> FastAPI:
    """Build the app. The keyword arguments replace the real components (used by the tests)."""
    setup_logging()
    app = FastAPI(title="Research Navigator for Astronomy", version="1.0",
                  description="Retrieval-augmented question answering over NASA ADS astronomy papers.")
    state: dict = {}

    def collection():
        if "collection" not in state:
            if get_collection is not None:
                state["collection"] = get_collection()
            else:
                from astro_rag.vector_store import get_collection as load
                try:
                    state["collection"] = load()
                except RuntimeError as e:        # CollectionMissing or an index built by another version
                    raise HTTPException(503, str(e)) from e
        return state["collection"]

    def filters(opts: RetrievalOptions) -> SearchFilters | None:
        if opts.topic is not None and opts.topic not in cfg.ASTRONOMY_TOPICS:
            raise HTTPException(422, f"Unknown topic '{opts.topic}'. Valid: {list(cfg.ASTRONOMY_TOPICS)}")
        try:
            return SearchFilters(topic=opts.topic, year_from=opts.year_from, year_to=opts.year_to,
                                 min_citations=opts.min_citations)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/health")
    def health() -> dict:
        """Liveness plus the active configuration (does not load the models)."""
        return {"status": "ok", "collection": cfg.COLLECTION_NAME, "embed_model": cfg.EMBED_MODEL_NAME,
                "gemini_model": cfg.GEMINI_MODEL, "index_version": cfg.INDEX_VERSION}

    @app.get("/topics")
    def topics() -> dict:
        """Valid values for the `topic` filter."""
        return {"topics": list(cfg.ASTRONOMY_TOPICS)}

    @app.post("/search")
    def search(req: SearchRequest) -> dict:
        """Retrieval only (no LLM): hybrid search + reranker + optional boosts."""
        run = search_fn
        if run is None:
            from astro_rag.retrieval import retrieve as run
        hits = run(req.query, collection(), filters=filters(req), hybrid=req.hybrid, rerank=req.rerank,
                   recency_weight=req.recency_weight, citation_weight=req.citation_weight)
        return {"query": req.query, "n_hits": len(hits), "hits": [{
            "id": h.id, "text": h.text, "bibcode": h.meta.get("bibcode"), "title": h.meta.get("title"),
            "year": h.meta.get("year"), "topic": h.meta.get("topic"), "section": h.meta.get("section", "abstract"),
            "citation_count": h.meta.get("citation_count", 0),
            "scores": {"dense": h.dense_score, "bm25": h.bm25_score, "rrf": h.rrf_score,
                       "rerank": h.rerank_score, "final": h.final_score},
        } for h in hits[:req.n_results]]}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        """Full RAG answer with numbered sources and a check that every cited [n] exists."""
        run = ask_fn
        if run is None:
            from astro_rag.rag import generate_answer_with_rag as run
        try:
            result = run(
                req.question, collection(), n_results=req.n_results, model_name=req.model or cfg.GEMINI_MODEL,
                filters=filters(req), hybrid=req.hybrid, rerank=req.rerank,
                recency_weight=req.recency_weight, citation_weight=req.citation_weight,
                history=[(t.question, t.answer) for t in req.history] or None,
            )
        except EnvironmentError as e:             # e.g. GEMINI_API_KEY not set
            raise HTTPException(503, str(e)) from e
        cites = check_citations(result.answer, len(result.sources))
        return {
            "question": result.question, "standalone_question": result.standalone_question,
            "answer": result.answer,
            "sources": [{"number": i, "bibcode": s.bibcode, "title": s.title, "pub": s.pub, "year": s.year,
                         "citation_count": s.citation_count, "url": s.url}
                        for i, s in enumerate(result.sources, 1)],
            "citations": {"cited": list(cites.cited), "invalid": list(cites.invalid)},
        }

    @app.post("/bibtex", response_class=PlainTextResponse)
    def bibtex(req: BibtexRequest) -> str:
        """BibTeX entries from the NASA ADS export service."""
        run = bibtex_fn
        if run is None:
            from astro_rag.bibtex import export_bibtex as run
        try:
            return run(cfg.get_ads_token(), req.bibcodes)
        except EnvironmentError as e:
            raise HTTPException(503, str(e)) from e
        except Exception as e:                    # ADS rejected the request / network problem
            raise HTTPException(502, f"NASA ADS export failed: {e}") from e

    @app.post("/feedback")
    def feedback(req: FeedbackRequest) -> dict:
        """Store a thumbs up / down for an answer (appended to data/feedback.jsonl)."""
        from astro_rag.feedback import log_feedback
        kwargs = {"path": feedback_path} if feedback_path else {}
        return log_feedback(req.model_dump(), **kwargs)

    return app


app = create_app()
