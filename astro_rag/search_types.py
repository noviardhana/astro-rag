"""Shared data types for the search stage (filters and hits)."""
from __future__ import annotations

from dataclasses import dataclass


def to_int(value) -> int:
    """Angka metadata (tahun, jumlah sitasi) sebagai int >= 0; 0 jika kosong atau tidak valid."""
    try:
        return max(0, int(float(value or 0)))
    except (TypeError, ValueError, OverflowError):
        return 0


@dataclass(frozen=True)
class SearchFilters:
    """Search filter: topic, year range (inclusive) and/or a minimum citation count."""

    topic: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    min_citations: int | None = None

    def __post_init__(self) -> None:
        if (self.year_from is not None and self.year_to is not None
                and self.year_from > self.year_to):
            raise ValueError(f"Tahun awal ({self.year_from}) lebih besar dari tahun akhir ({self.year_to}).")

    def is_empty(self) -> bool:
        return (not self.topic and self.year_from is None and self.year_to is None
                and not self.min_citations)

    def year_bounds(self) -> tuple[int, int] | None:
        """(lower, upper) bounds; an unset side gets a permissive value. None if there is no year filter."""
        if self.year_from is None and self.year_to is None:
            return None
        lo = self.year_from if self.year_from is not None else 1
        hi = self.year_to if self.year_to is not None else 9999
        return lo, hi

    def to_chroma_where(self) -> dict | None:
        """ChromaDB `where` expression; None if there is no filter."""
        conds: list[dict] = []
        if self.topic:
            conds.append({"topic": self.topic})
        bounds = self.year_bounds()
        if bounds:
            conds.append({"year": {"$gte": bounds[0]}})
            conds.append({"year": {"$lte": bounds[1]}})
        if self.min_citations:
            conds.append({"citation_count": {"$gte": int(self.min_citations)}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}


@dataclass
class Hit:
    """One retrieved chunk together with its score from each stage."""

    id: str
    text: str
    meta: dict
    dense_rank: int | None = None
    dense_score: float | None = None      # cosine similarity
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    recency_score: float | None = None    # 0..1, only set when a recency / citation boost is applied
    authority_score: float | None = None  # 0..1, log-scaled citation count relative to the candidates
    final_score: float | None = None      # relevance + boosts; None when no boost was applied
