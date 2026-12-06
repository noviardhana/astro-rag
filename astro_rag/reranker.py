"""Cross-encoder reranker: scores (question, chunk) pairs directly."""
from __future__ import annotations

import logging
from functools import lru_cache

from . import config as cfg
from .search_types import Hit

log = logging.getLogger(__name__)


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
