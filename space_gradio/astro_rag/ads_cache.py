"""Per-window cache for NASA ADS results, so `collect` can run incrementally.

Each (topic, year window) is stored as one JSON file:

    {"schema": 1, "topic": ..., "year_from": ..., "year_to": ...,
     "rows": <rows requested when first fetched>, "fetched_at": "YYYY-MM-DD", "records": [...]}

Policy (see `plan_fetch`):
  * closed window (its last year is before the current year) and cached -> skipped, 0 requests;
  * open window (contains the current year) and cached                    -> only papers ADS
    recorded after `fetched_at` are fetched and merged ("delta");
  * missing, corrupt, outdated schema, or fewer rows than requested        -> full fetch.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from . import config as cfg

FETCH, DELTA, SKIP = "fetch", "delta", "skip"


def window_path(topic: str, year_from: int, year_to: int, cache_dir: Path = cfg.ADS_CACHE_DIR) -> Path:
    """File that holds one (topic, window) result."""
    return Path(cache_dir) / f"{topic}_{year_from}-{year_to}.json"


def load_window(path: Path) -> dict | None:
    """Read a cache entry; None if missing, unreadable, or written with another schema."""
    try:
        entry = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(entry, dict) or entry.get("schema") != cfg.ADS_CACHE_SCHEMA:
        return None
    if not isinstance(entry.get("records"), list):
        return None
    return entry


def save_window(path: Path, topic: str, year_from: int, year_to: int,
                rows: int, records: list[dict], fetched_at: date) -> None:
    """Write a cache entry atomically (temp file + rename) so an interrupted run never corrupts it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"schema": cfg.ADS_CACHE_SCHEMA, "topic": topic, "year_from": year_from,
             "year_to": year_to, "rows": rows, "fetched_at": fetched_at.isoformat(),
             "records": records}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def plan_fetch(entry: dict | None, rows_requested: int, year_to: int,
               today: date, refresh: bool = False) -> str:
    """Decide what to do for one window: FETCH (full), DELTA (new papers only) or SKIP."""
    if refresh or entry is None:
        return FETCH
    if int(entry.get("rows", 0)) < rows_requested:      # caller now wants more papers per window
        return FETCH
    if year_to >= today.year:                           # open window: new papers keep arriving
        return DELTA
    return SKIP


def delta_start(entry: dict) -> str:
    """Start date (YYYY-MM-DD) for the `entdate` filter: one day before the last fetch, as a safety margin."""
    last = date.fromisoformat(entry["fetched_at"])
    return (last - timedelta(days=1)).isoformat()


def merge_records(old: list[dict], new: list[dict]) -> list[dict]:
    """Union by bibcode; a newly fetched record replaces the cached one."""
    merged = {r["bibcode"]: r for r in old}
    for r in new:
        merged[r["bibcode"]] = r
    return list(merged.values())
