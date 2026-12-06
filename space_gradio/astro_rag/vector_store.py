"""Stage 5 - Vector storage (ChromaDB, cosine)."""
from __future__ import annotations

import logging
from pathlib import Path

import chromadb
import numpy as np
from langchain_core.documents import Document
from tqdm import tqdm

from . import config as cfg

log = logging.getLogger(__name__)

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

