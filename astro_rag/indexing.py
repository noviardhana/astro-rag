"""Tahap 2-5: pembersihan s.d. penyimpanan vektor."""
from __future__ import annotations

import chromadb
import logging
import numpy as np
import pandas as pd
import re
from functools import lru_cache
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from tqdm import tqdm
from typing import TYPE_CHECKING
from . import config as cfg

log = logging.getLogger(__name__)


# ===== preprocessing ==================================================
# Stage 2 - Text cleaning.
_RE_WHITESPACE = re.compile(r"\s+")
_RE_BRACKETS   = re.compile(r"[{}[\]<>]")
_RE_BACKSLASH  = re.compile(r"\\+")
_RE_DASHES     = re.compile(r"[–—]")


def clean_text(text: str) -> str:
    """Clean and normalize a single string."""
    if not isinstance(text, str):
        return ""
    text = _RE_WHITESPACE.sub(" ", text)
    text = _RE_BRACKETS.sub("", text)
    text = _RE_BACKSLASH.sub("", text)
    text = _RE_DASHES.sub("-", text)
    return text.strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Combine title + abstract + keyword into a 'content' column, then clean it.

    Letter case is preserved (CMB, AGN, "Type Ia" matter to the LLM).
    """
    df = df.copy()
    empty = pd.Series("", index=df.index)
    title    = df["title"].fillna("")    if "title"    in df.columns else empty
    abstract = df["abstract"].fillna("") if "abstract" in df.columns else empty
    keyword  = df["keyword"].fillna("")  if "keyword"  in df.columns else empty

    df["content"] = title + ". " + abstract + " " + keyword

    for col in ("title", "abstract", "keyword", "content"):
        if col in df.columns:
            df[col] = df[col].apply(clean_text)

    df = df[df["content"].str.strip() != ""].drop_duplicates(subset=["content"])
    return df.reset_index(drop=True)


def prepare_dataframe(df_raw: pd.DataFrame, min_chars: int = cfg.MIN_CONTENT_LEN) -> pd.DataFrame:
    """Select the columns in use, clean them, and drop content that is too short."""
    cols = [c for c in ("bibcode", "title", "abstract", "keyword", "pub", "year", "topic", "citation_count")
            if c in df_raw.columns]
    df = clean_dataframe(df_raw[cols].copy())
    return df[df["content"].str.len() > min_chars].reset_index(drop=True)


# ===== chunking ==================================================
# Stage 3 - Split text into chunks (LangChain Document + metadata).
METADATA_COLS = ("bibcode", "title", "year", "pub", "keyword", "topic", "arxiv_id", "citation_count")
SECTION_ABSTRACT, SECTION_FULLTEXT = "abstract", "fulltext"
FALLBACK_COL  = "abstract"          # column used when `text_col` is missing


def _meta_str(value) -> str:
    """None / NaN -> '' (not the string 'nan'); anything else -> str(value)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value)


def _year_int(value) -> int:
    """Year as int (so ChromaDB can filter it numerically); 0 if invalid."""
    try:
        year = int(float(value))
    except (TypeError, ValueError):
        return 0
    return year if 1000 <= year <= 3000 else 0


def _meta_value(column: str, value):
    """Metadata value for one column: numeric columns become int, everything else str."""
    if column == "year":
        return _year_int(value)
    if column == "citation_count":
        return _count_int(value)
    return _meta_str(value)


def _count_int(value) -> int:
    """Citation count as a non-negative int (so ChromaDB can filter it numerically); 0 if invalid."""
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return 0


def chunk_from_content(
    df: pd.DataFrame,
    text_col: str = "content",
    chunk_size: int = cfg.CHUNK_SIZE,
    chunk_overlap: int = cfg.CHUNK_OVERLAP,
    section: str = SECTION_ABSTRACT,
) -> list[Document]:
    """Split a text column into chunks; metadata (bibcode, title, year, ...) is carried along.

    `section` ("abstract" or "fulltext") is stored in every chunk's metadata so abstract and
    full-text chunks of the same paper can be told apart (and indexed incrementally).
    """
    if df.empty:
        raise ValueError("DataFrame kosong.")

    if text_col not in df.columns:
        if FALLBACK_COL in df.columns:
            log.warning(f"⚠️  Kolom '{text_col}' tidak ada, memakai '{FALLBACK_COL}'.")
            text_col = FALLBACK_COL
        else:
            raise ValueError(f"Tidak ada kolom '{text_col}' maupun '{FALLBACK_COL}'. "
                             f"Kolom tersedia: {list(df.columns)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )

    meta_cols = [c for c in METADATA_COLS if c in df.columns]
    texts: list[str] = []
    metadatas: list[dict] = []

    for row in df[meta_cols + [text_col]].itertuples(index=False):
        text = _meta_str(getattr(row, text_col)).strip()
        if not text or text == "nan":
            continue
        texts.append(text)
        metadatas.append({
            **{c: _meta_value(c, getattr(row, c)) for c in meta_cols},
            "section": section,
        })

    if not texts:
        raise ValueError(f"Tidak ada teks valid di kolom '{text_col}'.")

    docs = splitter.create_documents(texts, metadatas=metadatas)
    log.info(f"✅ {len(docs)} chunk dari {len(texts)} dokumen "
          f"(kolom '{text_col}', chunk_size={chunk_size}, overlap={chunk_overlap}).")
    return docs


# ===== embedding ==================================================
# Stage 4 - Embedding (vector representation) with SentenceTransformer.
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer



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


# ===== vector_store ==================================================
# Stage 5 - Vector storage (ChromaDB, cosine).
_clients: dict[str, "chromadb.ClientAPI"] = {}


class CollectionMissing(RuntimeError):
    """The requested collection does not exist yet (run `python main.py index`)."""


def _get_client(persist_path: Path | str = cfg.CHROMA_DIR):
    key = str(persist_path)
    if key not in _clients:
        _clients[key] = chromadb.PersistentClient(path=key)
    return _clients[key]


def _clean_metadata(meta: dict) -> dict:
    """ChromaDB only accepts str/int/float/bool: drop the embedding and turn None into ''."""
    clean = {}
    for k, v in meta.items():
        if k == "embedding" or isinstance(v, np.ndarray):
            continue
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is None:
            clean[k] = ""
        else:
            clean[k] = str(v)
    return clean


def _check_compat(collection) -> None:
    """Reject an index built with a different embedding model / schema.

    Important: another model with the same dimension (e.g. 384) does NOT raise an error in
    ChromaDB, but the search results would be random. That is why the model and schema version
    are recorded in the collection metadata.
    """
    meta = collection.metadata or {}
    stored_model = meta.get("embed_model")
    stored_version = str(meta.get("index_version", ""))
    if stored_model != cfg.EMBED_MODEL_NAME or stored_version != cfg.INDEX_VERSION:
        raise RuntimeError(
            "Indeks ChromaDB tidak cocok dengan konfigurasi saat ini "
            f"(indeks: model={stored_model or 'tidak tercatat'}, versi={stored_version or '-'}; "
            f"konfigurasi: model={cfg.EMBED_MODEL_NAME}, versi={cfg.INDEX_VERSION}). "
            "Bangun ulang dengan:  python main.py index"
        )


def store_to_chroma(
    chunks: list[Document],
    collection_name: str = cfg.COLLECTION_NAME,
    persist_path: Path | str = cfg.CHROMA_DIR,
    batch_size: int = 1000,
    reset: bool = True,
):
    """Store embedded chunks in a persistent ChromaDB collection.

    * COSINE distance (Chroma's default is L2, which makes `1 - distance` wrong).
    * The embedding model and schema version are recorded in the collection metadata (see `_check_compat`).
    * Deterministic IDs (`bibcode::a0`, `bibcode::f3` = abstract / full-text chunk number) plus upsert,
      so re-running is safe.
    * reset=True (default): the collection is deleted and rebuilt so no stale data remains.
    """
    if not chunks:
        raise ValueError("Tidak ada chunk untuk disimpan.")

    client = _get_client(persist_path)
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass  # collection does not exist yet

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embed_model": cfg.EMBED_MODEL_NAME,
                  "index_version": cfg.INDEX_VERSION},
    )
    _check_compat(collection)       # reset=False on an incompatible old collection -> clear error
    log.info(f"✅ Koleksi '{collection_name}' siap di '{persist_path}' (cosine, model={cfg.EMBED_MODEL_NAME})")

    ids, embeddings, documents, metadatas = [], [], [], []
    counter: dict[tuple[str, str], int] = {}

    for doc in chunks:
        emb = doc.metadata.get("embedding")
        if emb is None:
            continue
        bibcode = str(doc.metadata.get("bibcode") or "nobibcode")
        section = str(doc.metadata.get("section") or "abstract")
        n = counter.get((bibcode, section), 0)
        counter[(bibcode, section)] = n + 1

        ids.append(f"{bibcode}::{section[0]}{n}")
        embeddings.append(emb.tolist())
        documents.append(doc.page_content)
        metadatas.append(_clean_metadata(doc.metadata))

    total = len(ids)
    if total == 0:
        log.warning("⚠️  Tidak ada chunk ber-embedding. Tidak ada yang disimpan.")
        return collection

    for start in tqdm(range(0, total, batch_size), desc="💾 Menyimpan ke ChromaDB", unit="batch"):
        end = start + batch_size
        collection.upsert(ids=ids[start:end], embeddings=embeddings[start:end],
                          documents=documents[start:end], metadatas=metadatas[start:end])

    log.info(f"✅ {total} chunk tersimpan di koleksi '{collection_name}'.")
    return collection


def get_collection(
    collection_name: str = cfg.COLLECTION_NAME,
    persist_path: Path | str = cfg.CHROMA_DIR,
):
    """Get an existing collection and make sure it matches the current model configuration."""
    try:
        collection = _get_client(persist_path).get_collection(name=collection_name)
    except Exception as e:
        raise CollectionMissing(
            f"Koleksi '{collection_name}' belum ada di '{persist_path}'. "
            f"Jalankan dulu:  python main.py index"
        ) from e
    _check_compat(collection)
    return collection


def refresh_citation_metadata(collection, counts: dict[str, int], page_size: int = 5000) -> int:
    """Update `citation_count` on existing chunks without re-embedding; returns the number of chunks changed.

    Chunks whose paper is not in `counts` are left alone. (The in-memory BM25 index is built once per
    process, so a running app needs its "reload collection" button to see the new numbers.)
    """
    changed = 0
    offset = 0
    while True:
        page = collection.get(include=["metadatas"], limit=page_size, offset=offset)
        ids, metas = page["ids"], page["metadatas"]
        if not ids:
            break
        upd_ids, upd_metas = [], []
        for cid, meta in zip(ids, metas):
            meta = meta or {}
            new = counts.get(str(meta.get("bibcode", "")))
            if new is not None and meta.get("citation_count") != new:
                upd_ids.append(cid)
                upd_metas.append({"citation_count": int(new)})
        if upd_ids:
            collection.update(ids=upd_ids, metadatas=upd_metas)
            changed += len(upd_ids)
        offset += len(ids)
        if len(ids) < page_size:
            break
    return changed


def indexed_keys(collection, page_size: int = 5000) -> set[tuple[str, str]]:
    """{(bibcode, section)} already present in the collection; used for incremental indexing."""
    keys: set[tuple[str, str]] = set()
    offset = 0
    while True:
        page = collection.get(include=["metadatas"], limit=page_size, offset=offset)
        got = page["metadatas"]
        if not got:
            break
        keys.update((str(m.get("bibcode", "")), str(m.get("section") or "abstract")) for m in got if m)
        offset += len(got)
        if len(got) < page_size:
            break
    return keys
