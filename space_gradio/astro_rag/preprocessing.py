"""Stage 2 - Text cleaning."""
from __future__ import annotations

import re

import pandas as pd

from . import config as cfg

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
