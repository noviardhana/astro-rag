"""Stage 3 - Split text into chunks (LangChain Document + metadata)."""
from __future__ import annotations

import logging
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config as cfg

log = logging.getLogger(__name__)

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
