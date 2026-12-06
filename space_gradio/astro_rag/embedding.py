"""Stage 4 - Embedding (vector representation) with SentenceTransformer."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from langchain_core.documents import Document
from tqdm import tqdm

from . import config as cfg

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def get_embed_model(model_name: str = cfg.EMBED_MODEL_NAME) -> "SentenceTransformer":
    """Load the model once (cached) on the best available device."""
    from sentence_transformers import SentenceTransformer

    device = cfg.get_device()
    log.info(f"🔧 Memuat model '{model_name}' di {device.upper()}...")
    return SentenceTransformer(model_name, device=device)


def with_prefix(text: str, kind: str, model_name: str = cfg.EMBED_MODEL_NAME) -> str:
    """Add the prefix E5 models require ("query: " / "passage: "); other models get none.

    The prefix is only applied at encode time and is never stored in the chunk text.
    """
    if kind not in ("query", "passage"):
        raise ValueError("kind harus 'query' atau 'passage'.")
    return f"{kind}: {text}" if "e5" in model_name.lower() else text


def embed_query(text: str, model: "SentenceTransformer | None" = None) -> list[list[float]]:
    """Embed one query. Returns [[...]], the shape ChromaDB expects for `query_embeddings`."""
    model = model or get_embed_model()
    return model.encode([with_prefix(text, "query")], normalize_embeddings=True,
                        convert_to_numpy=True).tolist()


def embed_chunks(
    chunks: list[Document],
    model: "SentenceTransformer | None" = None,
    batch_size: int = cfg.EMBED_BATCH_SIZE,
) -> list[Document]:
    """Embed all chunks; vectors are stored in metadata['embedding'] (np.ndarray, normalized)."""
    if not chunks:
        log.warning("⚠️  Tidak ada chunk untuk di-embed.")
        return chunks

    model = model or get_embed_model()
    embed_dim = model.get_sentence_embedding_dimension()

    valid_idx = [i for i, d in enumerate(chunks) if d.page_content.strip()]
    skipped = len(chunks) - len(valid_idx)
    if skipped:
        log.warning(f"⚠️  {skipped} chunk kosong dilewati.")

    texts = [with_prefix(chunks[i].page_content, "passage") for i in valid_idx]
    n = len(texts)
    if n == 0:
        log.warning("⚠️  Semua chunk kosong. Tidak ada yang di-embed.")
        return chunks

    all_emb = np.zeros((n, embed_dim), dtype=np.float32)
    failed: list[int] = []

    for b, start in enumerate(tqdm(range(0, n, batch_size), desc=f"🔢 Embedding {n} chunk", unit="batch")):
        batch = texts[start:start + batch_size]
        try:
            all_emb[start:start + len(batch)] = model.encode(
                batch, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True,
            )
        except Exception as e:
            failed.append(b)   # rows stay zero vectors
            log.warning(f"⚠️  Batch {b} (index {start}) gagal: {e}")

    if failed:
        log.warning(f"⚠️  {len(failed)} batch gagal dan diisi vektor nol: {failed}")

    for rank, doc_idx in enumerate(valid_idx):
        chunks[doc_idx].metadata["embedding"] = all_emb[rank]

    log.info(f"✅ {n}/{len(chunks)} chunk ter-embed (dim={embed_dim}).")
    return chunks
