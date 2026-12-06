"""Orchestration of the pipeline stages (used by main.py)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import config as cfg

log = logging.getLogger(__name__)


def run_collect(
    rows_per_period: int = cfg.ROWS_PER_PERIOD,
    year_from: int = cfg.ADS_START_YEAR,
    year_to: int = cfg.ADS_END_YEAR,
    output: Path = cfg.DATASET_PATH,
    refresh: bool = False,
    cache_dir: Path = cfg.ADS_CACHE_DIR,
) -> Path:
    """Stage 1: NASA ADS -> per-window cache -> CSV. Incremental unless `refresh` is set."""
    from .ads_client import collect_astronomy_data, save_dataset

    df = collect_astronomy_data(cfg.get_ads_token(), rows_per_period=rows_per_period,
                                year_from=year_from, year_to=year_to,
                                cache_dir=cache_dir, refresh=refresh)
    if df.empty:
        raise RuntimeError("Tidak ada data yang berhasil diambil dari NASA ADS.")

    decade = (pd.to_numeric(df["year"], errors="coerce") // 10 * 10).astype("Int64")
    log.info("\nSebaran paper per dekade:")
    log.info(decade.value_counts().sort_index().to_string())
    return save_dataset(df, output)


def run_fulltext(
    input_path: Path = cfg.DATASET_PATH,
    limit: int | None = None,
    topic: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    delay: float = cfg.ARXIV_DELAY,
    max_chars: int = cfg.FULLTEXT_MAX_CHARS,
    retry_failed: bool = False,
) -> dict[str, int]:
    """Optional stage: resolve arXiv ids via ADS, then download and cache the full texts.

    Resumable: ids already resolved and papers already downloaded are skipped.
    """
    from .ads_client import load_dataset, resolve_arxiv_ids
    from .fulltext import (fetch_fulltexts, load_arxiv_ids, load_status, save_arxiv_ids,
                           select_papers)

    df = load_dataset(input_path)
    ids = load_arxiv_ids()
    unresolved = [b for b in df["bibcode"] if b not in ids]
    if unresolved:
        log.info(f"🔗 {len(unresolved)} paper belum punya arXiv id; menanyakan ke NASA ADS...")
        ids.update(resolve_arxiv_ids(cfg.get_ads_token(), unresolved))
        save_arxiv_ids(ids)
    with_preprint = sum(1 for b in df["bibcode"] if ids.get(b))
    log.info(f"📎 {with_preprint}/{len(df)} paper punya preprint arXiv.")

    todo = select_papers(df, ids, load_status(), topic, year_from, year_to, retry_failed)
    if limit is not None:
        log.info(f"⬇️  {len(todo)} paper menunggu; memproses maksimum {limit}.")
    else:
        log.info(f"⬇️  {len(todo)} paper akan diunduh (jeda {delay}s per paper).")
    counts = fetch_fulltexts(todo, limit=limit, delay=delay, max_chars=max_chars)
    log.info(f"✅ Selesai: {counts['ok']} berhasil, {counts['missing']} tanpa teks, {counts['error']} error.")
    return counts


def run_citations(
    input_path: Path = cfg.DATASET_PATH,
    refresh: bool = False,
    update_index: bool = True,
) -> dict[str, int]:
    """Optional stage: fetch ADS citation counts into `data/citation_counts.json`.

    Only papers without a saved count are queried unless `refresh` is set (counts change over time).
    With `update_index`, the counts are also written into the existing ChromaDB chunks, no re-embedding.
    """
    from .ads_client import load_dataset
    from .citation_counts import fetch_citation_counts, load_counts, save_counts
    from .vector_store import get_collection, refresh_citation_metadata

    df = load_dataset(input_path)
    counts = load_counts()
    todo = [b for b in df["bibcode"] if refresh or b not in counts]
    if todo:
        log.info(f"📈 {len(todo)} paper dikirim ke NASA ADS untuk citation_count...")
        counts.update(fetch_citation_counts(cfg.get_ads_token(), todo))
        save_counts(counts)
    else:
        log.info("✅ Semua paper sudah punya citation_count (pakai --refresh untuk memperbarui).")

    if update_index:
        try:
            changed = refresh_citation_metadata(get_collection(), counts)
            log.info(f"🔄 {changed} chunk di indeks diperbarui.")
        except RuntimeError as e:        # no index yet, or built by an older version
            log.warning(f"⚠️  Indeks tidak diperbarui: {e}")
    return counts


def run_index(
    input_path: Path = cfg.DATASET_PATH,
    persist_path: Path = cfg.CHROMA_DIR,
    reset: bool = True,
    update: bool = False,
    with_fulltext: bool = False,
):
    """Stages 2-5: CSV -> clean -> chunk -> embed -> store in ChromaDB.

    `update=True` keeps the existing collection and only embeds (paper, section) pairs that are
    not indexed yet, so adding a few new papers does not re-embed the whole corpus.
    `with_fulltext=True` also indexes cached arXiv full texts (see `run_fulltext`).
    """
    from .ads_client import load_dataset
    from .citation_counts import load_counts
    from .chunking import SECTION_ABSTRACT, SECTION_FULLTEXT, chunk_from_content
    from .embedding import embed_chunks
    from .fulltext import load_arxiv_ids, load_fulltext
    from .preprocessing import prepare_dataframe
    from .vector_store import CollectionMissing, get_collection, indexed_keys, store_to_chroma

    existing: set[tuple[str, str]] = set()
    if update:
        try:
            existing = indexed_keys(get_collection(persist_path=persist_path))
            reset = False
            log.info(f"♻️  Mode update: {len(existing)} (paper, bagian) sudah ada di indeks.")
        except CollectionMissing:
            log.info("ℹ️  Koleksi belum ada; membangun dari awal.")

    df = prepare_dataframe(load_dataset(input_path))
    arxiv_ids = load_arxiv_ids()
    df["arxiv_id"] = df["bibcode"].map(lambda b: arxiv_ids.get(b, ""))
    citation_counts = load_counts()
    df["citation_count"] = df["bibcode"].map(lambda b: citation_counts.get(b, 0))
    log.info(f"📄 {len(df)} dokumen siap diproses.")

    chunks = []
    new_abstracts = df[~df["bibcode"].map(lambda b: (b, SECTION_ABSTRACT) in existing)]
    if not new_abstracts.empty:
        chunks += chunk_from_content(new_abstracts, section=SECTION_ABSTRACT)

    if with_fulltext:
        ft = df[~df["bibcode"].map(lambda b: (b, SECTION_FULLTEXT) in existing)].copy()
        ft["fulltext"] = ft["bibcode"].map(load_fulltext)
        ft = ft[ft["fulltext"].str.len() > 0]
        log.info(f"📖 {len(ft)} paper punya teks penuh yang belum diindeks.")
        if not ft.empty:
            chunks += chunk_from_content(ft, text_col="fulltext", section=SECTION_FULLTEXT)

    if not chunks:
        log.info("✅ Tidak ada yang perlu diindeks; indeks sudah mutakhir.")
        return get_collection(persist_path=persist_path)
    chunks = embed_chunks(chunks)
    return store_to_chroma(chunks, persist_path=persist_path, reset=reset)
