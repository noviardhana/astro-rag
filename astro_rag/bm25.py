"""BM25 keyword search (own implementation, no extra dependencies)."""
from __future__ import annotations

import logging
import math
import re
from collections import Counter

import numpy as np

from .search_types import SearchFilters

log = logging.getLogger(__name__)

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
