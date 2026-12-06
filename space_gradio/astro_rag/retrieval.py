"""Stage 6a - Search: semantic (dense) + keyword (BM25) -> RRF fusion -> reranker."""
from __future__ import annotations

import math
from datetime import date

from . import config as cfg
from .bm25 import get_bm25_index
from .embedding import embed_query
from .reranker import rerank_hits
from .search_types import Hit, SearchFilters


def dense_search(
    query: str,
    collection,
    k: int = cfg.DENSE_CANDIDATES,
    filters: SearchFilters | None = None,
) -> list[Hit]:
    """Semantic search in ChromaDB; topic/year filters are applied inside the search."""
    total = collection.count()
    if total == 0 or k <= 0:
        return []

    raw = collection.query(
        query_embeddings=embed_query(query),
        n_results=min(k, total),
        where=filters.to_chroma_where() if filters else None,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for rank, (hid, doc, meta, dist) in enumerate(
        zip(raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]), 1
    ):
        hits.append(Hit(id=hid, text=doc, meta=meta or {}, dense_rank=rank,
                        dense_score=round(1.0 - dist, 4)))      # cosine distance -> similarity
    return hits


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = cfg.RRF_K,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Merge several rankings: score(id) = sum(weight / (k + rank)). No score normalization needed."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    for ranking, w in zip(ranked_lists, weights):
        for rank, hid in enumerate(ranking, 1):
            fused[hid] = fused.get(hid, 0.0) + w / (k + rank)
    return fused


def _meta_int(meta: dict, key: str) -> int:
    try:
        return max(0, int(float(meta.get(key) or 0)))
    except (TypeError, ValueError):
        return 0


def apply_boosts(
    hits: list[Hit],
    recency_weight: float = 0.0,
    citation_weight: float = 0.0,
    half_life: float = cfg.RECENCY_HALF_LIFE,
    current_year: int | None = None,
) -> list[Hit]:
    """Re-sort hits by relevance plus an optional recency and citation boost.

    final = relevance + recency_weight * recency + citation_weight * authority, where
      * relevance  = the rerank score (or the RRF score when the reranker is off), min-max scaled to 0..1
                     over the candidates, so the weights mean the same thing for every scorer;
      * recency    = 0.5 ** (age / half_life): 1.0 for this year, 0.5 one half-life ago, 0 if the year is unknown;
      * authority  = log(1 + citations) divided by the same value for the most cited candidate.
    With both weights at 0 the hits are returned untouched. A weight of 0.3 lets a very recent / very cited
    paper overtake one that is a bit more relevant; around 1.0 the boost dominates.
    """
    if recency_weight < 0 or citation_weight < 0:
        raise ValueError("Boost weights must be >= 0.")
    if not hits or (recency_weight == 0 and citation_weight == 0):
        return hits
    if half_life <= 0:
        raise ValueError("half_life must be > 0.")
    current_year = current_year or date.today().year

    base = [h.rerank_score if h.rerank_score is not None else h.rrf_score for h in hits]
    lo, hi = min(base), max(base)
    cites = [math.log1p(_meta_int(h.meta, "citation_count")) for h in hits]
    top_cites = max(cites)

    for h, b, c in zip(hits, base, cites):
        relevance = (b - lo) / (hi - lo) if hi > lo else 1.0
        year = _meta_int(h.meta, "year")
        h.recency_score = 0.5 ** (max(0, current_year - year) / half_life) if year > 0 else 0.0
        h.authority_score = c / top_cites if top_cites > 0 else 0.0
        h.final_score = relevance + recency_weight * h.recency_score + citation_weight * h.authority_score
    return sorted(hits, key=lambda h: h.final_score, reverse=True)


def retrieve(
    query: str,
    collection,
    filters: SearchFilters | None = None,
    hybrid: bool = True,
    rerank: bool = True,
    n_dense: int = cfg.DENSE_CANDIDATES,
    n_bm25: int = cfg.BM25_CANDIDATES,
    n_fused: int = cfg.FUSED_CANDIDATES,
    recency_weight: float = 0.0,
    citation_weight: float = 0.0,
) -> list[Hit]:
    """Fetch the most relevant chunks, best first.

    1. dense  : top-`n_dense` by semantic similarity
    2. bm25   : top-`n_bm25` by keywords (if hybrid)
    3. RRF    : fuse both rankings -> top-`n_fused`
    4. rerank : cross-encoder re-sorts the candidates (if rerank)
    5. boost  : optional recency / citation boost on top of relevance (see `apply_boosts`)
    """
    dense_hits = dense_search(query, collection, n_dense, filters)
    by_id: dict[str, Hit] = {h.id: h for h in dense_hits}
    ranked_lists = [[h.id for h in dense_hits]]

    if hybrid:
        index = get_bm25_index(collection)
        bm25_hits = index.search(query, n_bm25, filters)
        for rank, (i, score) in enumerate(bm25_hits, 1):
            hid = index.ids[i]
            hit = by_id.get(hid)
            if hit is None:
                hit = by_id[hid] = Hit(id=hid, text=index.texts[i], meta=index.metas[i])
            hit.bm25_rank, hit.bm25_score = rank, round(score, 4)
        ranked_lists.append([index.ids[i] for i, _ in bm25_hits])

    for hid, score in reciprocal_rank_fusion(ranked_lists).items():
        by_id[hid].rrf_score = score
    candidates = sorted(by_id.values(), key=lambda h: h.rrf_score, reverse=True)[:n_fused]

    if rerank:
        candidates = rerank_hits(query, candidates)
    return apply_boosts(candidates, recency_weight, citation_weight)
