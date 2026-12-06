"""BibTeX export of cited papers through the NASA ADS export service."""
from __future__ import annotations

import logging
import time
from typing import Callable

import requests

from . import config as cfg

log = logging.getLogger(__name__)


def export_bibtex(
    token: str,
    bibcodes: list[str],
    batch_size: int = cfg.ADS_EXPORT_BATCH,
    post: Callable[..., requests.Response] = requests.post,
) -> str:
    """BibTeX entries for `bibcodes` (duplicates dropped, order kept), as one string.

    Uses `POST /v1/export/bibtex` with a JSON body `{"bibcode": [...]}`; the reply's `export` field is the
    BibTeX text. Retries 429/5xx a few times and raises `requests.HTTPError` otherwise.
    """
    unique = list(dict.fromkeys(b for b in bibcodes if b))
    if not unique:
        return ""
    headers = {"Authorization": f"Bearer {token}"}
    chunks: list[str] = []
    for start in range(0, len(unique), batch_size):
        batch = unique[start:start + batch_size]
        for attempt in range(1, cfg.ADS_MAX_RETRIES + 1):
            response = post(cfg.ADS_EXPORT_URL, json={"bibcode": batch}, headers=headers, timeout=30)
            if response.status_code in cfg.RETRY_STATUS and attempt < cfg.ADS_MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            break
        chunks.append(str(response.json().get("export", "")).strip())
    return "\n\n".join(c for c in chunks if c) + "\n"
