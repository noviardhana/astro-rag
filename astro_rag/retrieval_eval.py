"""Retrieval-only evaluation: does a relevant paper show up in the top-k? (no LLM involved)

Chunk hits are collapsed to a paper ranking (first appearance of each bibcode), each paper is
labelled relevant / not relevant using the test set rules (see `testset.py`), and standard rank
metrics are computed per question.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .retrieval import retrieve
from .search_types import Hit, SearchFilters
from .testset import EvalItem

log = logging.getLogger(__name__)

DEFAULT_KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class RankedPaper:
    bibcode: str
    title: str
    text: str            # title + all retrieved chunks of this paper


def rank_papers(hits: list[Hit], max_papers: int | None = None) -> list[RankedPaper]:
    """Collapse best-first chunk hits into a best-first list of distinct papers."""
    order: list[str] = []
    titles: dict[str, str] = {}
    texts: dict[str, list[str]] = {}
    for hit in hits:
        key = hit.meta.get("bibcode") or hit.id
        if key not in texts:
            order.append(key)
            titles[key] = hit.meta.get("title", "")
            texts[key] = []
        texts[key].append(hit.text)
    papers = [RankedPaper(k, titles[k], titles[k] + " " + " ".join(texts[k])) for k in order]
    return papers[:max_papers] if max_papers else papers


def label_papers(item: EvalItem, papers: list[RankedPaper]) -> list[bool]:
    """Relevance flag per ranked paper: explicit bibcodes win, otherwise the keyword rule."""
    if item.relevant_bibcodes:
        gold = set(item.relevant_bibcodes)
        return [p.bibcode in gold for p in papers]
    return [item.matches_terms(p.text) for p in papers]


def hit_at_k(rels: list[bool], k: int) -> float:
    """1.0 if any of the top-k papers is relevant."""
    return float(any(rels[:k]))


def precision_at_k(rels: list[bool], k: int) -> float:
    """Fraction of the top-k papers that are relevant (k counts missing ranks as non-relevant)."""
    return sum(rels[:k]) / k


def recall_at_k(rels: list[bool], k: int, n_relevant: int) -> float:
    """Fraction of all known relevant papers found in the top-k (needs explicit relevant_bibcodes)."""
    return sum(rels[:k]) / n_relevant if n_relevant else 0.0


def reciprocal_rank(rels: list[bool]) -> float:
    """1 / rank of the first relevant paper (0 if none)."""
    for rank, rel in enumerate(rels, 1):
        if rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(rels: list[bool], k: int, n_relevant: int | None = None) -> float:
    """Binary nDCG@k.

    The ideal ranking puts all known relevant papers first. With explicit `relevant_bibcodes`
    that is `n_relevant`; with keyword rules it is the number of relevant papers in the retrieved
    pool, so the score measures ordering quality (relevant papers early), not corpus coverage.
    """
    gains = rels[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, rel in enumerate(gains) if rel)
    total = n_relevant if n_relevant is not None else sum(rels)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, total)))
    return dcg / ideal if ideal else 0.0


def score_item(item: EvalItem, rels: list[bool], ks: tuple[int, ...] = DEFAULT_KS) -> dict:
    """All metrics for one question given its per-rank relevance flags."""
    explicit = len(item.relevant_bibcodes) or None
    row: dict = {"mrr": reciprocal_rank(rels)}
    for k in ks:
        row[f"hit@{k}"] = hit_at_k(rels, k)
        row[f"precision@{k}"] = precision_at_k(rels, k)
        row[f"ndcg@{k}"] = ndcg_at_k(rels, k, explicit)
        if explicit:
            row[f"recall@{k}"] = recall_at_k(rels, k, explicit)
    return row


def evaluate_retrieval(
    collection,
    items: list[EvalItem],
    ks: tuple[int, ...] = DEFAULT_KS,
    hybrid: bool = True,
    rerank: bool = True,
    retriever: Callable[..., list[Hit]] = retrieve,
) -> pd.DataFrame:
    """Run retrieval for every test question and return one row of metrics per question."""
    rows = []
    for n, item in enumerate(items, 1):
        filters = None
        if item.year_from is not None or item.year_to is not None:
            filters = SearchFilters(year_from=item.year_from, year_to=item.year_to)
        hits = retriever(item.question, collection, filters=filters, hybrid=hybrid, rerank=rerank)
        papers = rank_papers(hits, max_papers=max(ks))
        rels = label_papers(item, papers)
        rows.append({
            "id": item.id, "language": item.language, "topic": item.topic, "question": item.question,
            "n_papers": len(papers),
            "relevance": "".join("1" if r else "0" for r in rels),
            **score_item(item, rels, ks),
        })
        log.info(f"  [{n}/{len(items)}] {item.id} MRR={rows[-1]['mrr']:.2f} "
              f"hit@{ks[-1]}={rows[-1][f'hit@{ks[-1]}']:.0f}  rel={rows[-1]['relevance']}")
    return pd.DataFrame(rows)
