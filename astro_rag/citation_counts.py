"""Citation counts from NASA ADS, kept in a small side file (bibcode -> count).

Citation counts keep changing, so they are not part of the cached ADS windows. The `citations` command
fills / refreshes `data/citation_counts.json`; `index` copies the numbers into the chunk metadata, which is
what the `--min-citations` filter and the citation boost use.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from tqdm import tqdm

from . import ads_client
from . import config as cfg

log = logging.getLogger(__name__)


def load_counts(path: Path = cfg.CITATIONS_PATH) -> dict[str, int]:
    """Read the saved bibcode -> citation count map ({} if the file does not exist yet)."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): int(v) for k, v in raw.items()} if isinstance(raw, dict) else {}


def save_counts(mapping: dict[str, int], path: Path = cfg.CITATIONS_PATH) -> None:
    """Persist the bibcode -> citation count map."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")


def fetch_citation_counts(token: str, bibcodes: list[str], batch_size: int = cfg.ADS_ID_BATCH,
                          delay: float = cfg.REQUEST_DELAY) -> dict[str, int]:
    """Ask ADS for `citation_count` in batches. Papers ADS does not return are mapped to 0.

    A batch that fails is skipped (logged), so its papers are tried again on the next run.
    """
    result: dict[str, int] = {}
    for start in tqdm(range(0, len(bibcodes), batch_size), desc="📈 Citation counts", unit="batch"):
        batch = bibcodes[start:start + batch_size]
        query = "bibcode:(" + " OR ".join(f'"{b}"' for b in batch) + ")"
        try:
            data = ads_client._ads_get(token, {"q": query, "fl": "bibcode,citation_count", "rows": len(batch)})
        except Exception as e:
            tqdm.write(f"  ❌ Gagal mengambil batch {start}: {e}")
            continue
        for doc in data.get("response", {}).get("docs", []):
            result[doc["bibcode"]] = int(doc.get("citation_count") or 0)
        for b in batch:
            result.setdefault(b, 0)
        time.sleep(delay)
    return result
