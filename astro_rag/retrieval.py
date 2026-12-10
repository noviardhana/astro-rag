"""Stage 6a - Search: semantic (dense) + keyword (BM25) -> RRF fusion -> reranker."""
from __future__ import annotations

import logging
import math
import numpy as np
import re
from collections import Counter
from datetime import date
from functools import lru_cache
from . import config as cfg
from .indexing import embed_query
from .search_types import Hit, SearchFilters

log = logging.getLogger(__name__)


# ===== bm25 ==================================================
# BM25 keyword search (own implementation, no extra dependencies).
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset(
    # English
    "a an and are as at be been by can do does for from has have how in into is it its of on or "
    "that the their these this those to was were what when where which who why will with".split()
    # Indonesian
    + "yang dan di ke dari untuk pada adalah ini itu dengan atau apa bagaimana mengapa kenapa "
      "dalam oleh sebagai juga dapat bisa akan sudah telah saja para antara".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, and apply a simple plural normalization (exoplanets -> exoplanet)."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


class BM25Index:
    """Okapi BM25 index (inverted index + numpy). Topic/year filters are applied at search time."""

    def __init__(self, ids: list[str], texts: list[str], metas: list[dict],
                 k1: float = 1.5, b: float = 0.75) -> None:
        self.ids, self.texts, self.metas = ids, texts, metas
        self.k1, self.b = k1, b
        n = len(ids)

        self.topics = np.array([str(m.get("topic", "")) for m in metas], dtype=object)
        self.years = np.array([self._year(m) for m in metas], dtype=np.int64)
        self.citations = np.array([self._count(m) for m in metas], dtype=np.int64)
        self.doc_len = np.zeros(n, dtype=np.float32)

        raw: dict[str, tuple[list[int], list[int]]] = {}
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len[i] = len(tokens)
            for term, tf in Counter(tokens).items():
                idx_list, tf_list = raw.setdefault(term, ([], []))
                idx_list.append(i)
                tf_list.append(tf)

        self.avgdl = float(self.doc_len.mean()) if n else 0.0
        self.postings = {t: (np.array(ix, dtype=np.int64), np.array(tf, dtype=np.float32))
                         for t, (ix, tf) in raw.items()}
        self.idf = {t: math.log(1.0 + (n - len(ix) + 0.5) / (len(ix) + 0.5))
                    for t, (ix, _) in raw.items()}

    @staticmethod
    def _year(meta: dict) -> int:
        try:
            return int(float(meta.get("year") or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _count(meta: dict) -> int:
        try:
            return int(float(meta.get("citation_count") or 0))
        except (TypeError, ValueError):
            return 0

    def _mask(self, filters: SearchFilters) -> np.ndarray:
        mask = np.ones(len(self.ids), dtype=bool)
        if filters.topic:
            mask &= self.topics == filters.topic
        bounds = filters.year_bounds()
        if bounds:
            mask &= (self.years >= bounds[0]) & (self.years <= bounds[1])
        if filters.min_citations:
            mask &= self.citations >= int(filters.min_citations)
        return mask

    def search(self, query: str, k: int, filters: SearchFilters | None = None) -> list[tuple[int, float]]:
        """Return [(document_index, score)] sorted descending; only documents with score > 0."""
        n = len(self.ids)
        if n == 0 or self.avgdl == 0 or k <= 0:
            return []

        scores = np.zeros(n, dtype=np.float32)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if posting is None:
                continue
            idx, tf = posting
            norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[idx] / self.avgdl)
            scores[idx] += self.idf[term] * tf * (self.k1 + 1.0) / (tf + norm)

        if filters is not None and not filters.is_empty():
            scores[~self._mask(filters)] = 0.0

        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        top = positive[np.argsort(-scores[positive], kind="stable")[:k]]
        return [(int(i), float(scores[i])) for i in top]


_cache: dict[tuple[str, int], BM25Index] = {}


def get_bm25_index(collection, page_size: int = 5000) -> BM25Index:
    """Build (once, then cache) the BM25 index over every chunk in the ChromaDB collection.

    Cache key = (collection id, chunk count), so the index is rebuilt automatically after re-indexing.
    """
    key = (str(getattr(collection, "id", collection.name)), collection.count())
    if key not in _cache:
        ids: list[str] = []
        texts: list[str] = []
        metas: list[dict] = []
        offset = 0
        while True:
            page = collection.get(include=["documents", "metadatas"], limit=page_size, offset=offset)
            got = page["ids"]
            if not got:
                break
            ids += got
            texts += page["documents"]
            metas += [m or {} for m in page["metadatas"]]
            offset += len(got)
            if len(got) < page_size:
                break
        _cache.clear()
        _cache[key] = BM25Index(ids, texts, metas)
        log.info(f"🔎 Indeks BM25 dibangun: {len(ids)} chunk.")
    return _cache[key]


# ===== reranker ==================================================
# Cross-encoder reranker: scores (question, chunk) pairs directly.
@lru_cache(maxsize=1)
def get_reranker(model_name: str = cfg.RERANK_MODEL_NAME):
    """Load the cross-encoder once (cached)."""
    from sentence_transformers import CrossEncoder

    device = cfg.get_device()
    log.info(f"🔧 Memuat reranker '{model_name}' di {device.upper()}...")
    return CrossEncoder(model_name, device=device, max_length=512)


def rerank_hits(query: str, hits: list[Hit], model=None) -> list[Hit]:
    """Re-sort `hits` by cross-encoder score.

    If the model cannot be loaded (e.g. no internet on the first download), the original order is
    kept and a warning is printed; search keeps working.
    """
    if not hits:
        return hits
    try:
        model = model or get_reranker()
    except Exception as e:
        log.warning(f"⚠️  Reranker tidak dapat dimuat ({e}); memakai urutan hasil hybrid.")
        return hits

    scores = model.predict([(query, h.text) for h in hits], batch_size=16, show_progress_bar=False)
    for h, s in zip(hits, scores):
        h.rerank_score = float(s)
    return sorted(hits, key=lambda h: h.rerank_score, reverse=True)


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
