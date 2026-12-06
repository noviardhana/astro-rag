"""Stage 1 - Fetch data from NASA ADS (1950 up to the current year), with an incremental cache."""
from __future__ import annotations

import logging
import re
import time
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
from tqdm import tqdm

from . import ads_cache as cache
from . import config as cfg

log = logging.getLogger(__name__)


def build_year_windows(
    start: int = cfg.ADS_START_YEAR,
    end: int = cfg.ADS_END_YEAR,
    step: int = cfg.ADS_YEAR_STEP,
) -> list[tuple[int, int]]:
    """Split [start, end] into consecutive windows, e.g. (1950, 1959) ... (2020, 2026)."""
    if start > end:
        raise ValueError(f"Tahun awal ({start}) lebih besar dari tahun akhir ({end}).")
    windows, y = [], start
    while y <= end:
        windows.append((y, min(y + step - 1, end)))
        y += step
    return windows


def _ads_get(token: str, params: dict) -> dict:
    """GET the ADS search endpoint with retries on rate limits / 5xx; returns the parsed JSON."""
    headers = {"Authorization": f"Bearer {token}"}
    for attempt in range(1, cfg.ADS_MAX_RETRIES + 1):
        response = requests.get(cfg.ADS_SEARCH_URL, params=params, headers=headers, timeout=30)
        if response.status_code in cfg.RETRY_STATUS and attempt < cfg.ADS_MAX_RETRIES:
            time.sleep(2 ** attempt)
            continue
        response.raise_for_status()
        break
    return response.json()


def get_ads_papers(
    token: str,
    body: str,
    rows: int = 100,
    year_from: int = cfg.ADS_START_YEAR,
    year_to: int = cfg.ADS_END_YEAR,
    entered_after: str | None = None,
) -> pd.DataFrame:
    """Fetch refereed papers from NASA ADS for one query and one year range.

    `entered_after` ("YYYY-MM-DD") keeps only records ADS ingested from that date on
    (`entdate` filter); this is how an incremental update asks for new papers only.

    Returns a DataFrame [bibcode, author, pub, title, year, keyword, abstract],
    or an empty DataFrame when nothing usable came back.
    """
    query = f"body:({body}) AND year:[{year_from} TO {year_to}]"
    if entered_after:
        query += f" AND entdate:[{entered_after} TO {date.today().isoformat()}]"
    params = {
        "q":    query,
        "fl":   cfg.ADS_FIELDS,
        "rows": min(rows, cfg.ADS_MAX_ROWS),
        "sort": "score desc",
        "fq":   "property:refereed",
    }
    docs = _ads_get(token, params).get("response", {}).get("docs", [])
    if not docs:
        return pd.DataFrame()

    df = pd.DataFrame(docs)

    # Old papers often lack an abstract -> the column may be missing entirely
    if any(c not in df.columns for c in cfg.REQUIRED_COLS):
        return pd.DataFrame()

    keep = [c for c in cfg.ADS_FIELDS.split(",") if c in df.columns]
    df = df[keep].copy()

    for col in cfg.LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else ("" if pd.isna(x) else x)
            )

    df = df.dropna(subset=list(cfg.REQUIRED_COLS))
    df = df[df["abstract"].astype(str).str.strip() != ""]
    return df.reset_index(drop=True)


def _to_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts (NaN becomes "")."""
    return df.fillna("").astype(object).to_dict("records") if not df.empty else []


def collect_astronomy_data(
    token: str,
    topics: dict[str, str] | None = None,
    rows_per_period: int = cfg.ROWS_PER_PERIOD,
    year_from: int = cfg.ADS_START_YEAR,
    year_to: int = cfg.ADS_END_YEAR,
    year_step: int = cfg.ADS_YEAR_STEP,
    cache_dir: Path = cfg.ADS_CACHE_DIR,
    refresh: bool = False,
    fetcher: Callable[..., pd.DataFrame] = get_ads_papers,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Collect papers for every topic x year window, reusing the per-window cache.

    Windows are fetched separately because ADS sorts by relevance: one 1950-now query would be
    dominated by recent papers and leave the old decades nearly empty. Thanks to the cache a
    repeat run only touches the open (current) window, and only asks for papers ADS added since
    the previous run. `refresh=True` ignores the cache and refetches everything.

    `fetcher`, `today` and `sleep` exist so tests can run without network or waiting.
    """
    topics = topics or cfg.ASTRONOMY_TOPICS
    today = today or date.today()
    windows = build_year_windows(year_from, year_to, year_step)
    jobs = [(t, q, w) for t, q in topics.items() for w in windows]
    log.info(f"📅 Rentang tahun: {year_from}-{year_to} ({len(windows)} window) | "
          f"{len(topics)} topik | {len(jobs)} window total")

    frames: list[pd.DataFrame] = []
    stats = {cache.SKIP: 0, cache.DELTA: 0, cache.FETCH: 0, "error": 0}
    pbar = tqdm(jobs, desc="📡 Fetching", unit="win")
    for topic, body_query, (y0, y1) in pbar:
        pbar.set_postfix_str(f"{topic} {y0}-{y1}")
        path = cache.window_path(topic, y0, y1, cache_dir)
        entry = cache.load_window(path)
        action = cache.plan_fetch(entry, rows_per_period, y1, today, refresh)
        records = entry["records"] if entry else []

        try:
            if action == cache.DELTA:
                try:
                    new = fetcher(token, body_query, rows=rows_per_period, year_from=y0, year_to=y1,
                                  entered_after=cache.delta_start(entry))
                except requests.HTTPError as e:
                    # ADS rejected the entdate query -> fall back to refetching the whole window
                    tqdm.write(f"  ⚠️  Delta '{topic}' {y0}-{y1} ditolak ({e}); mengambil ulang seluruh window.")
                    action = cache.FETCH
                    records = []
                    new = fetcher(token, body_query, rows=rows_per_period, year_from=y0, year_to=y1)
                    sleep(cfg.REQUEST_DELAY)
                records = cache.merge_records(records, _to_records(new))
                cache.save_window(path, topic, y0, y1, max(int(entry["rows"]), rows_per_period),
                                  records, today)
            elif action == cache.FETCH:
                new = fetcher(token, body_query, rows=rows_per_period, year_from=y0, year_to=y1)
                records = _to_records(new)
                cache.save_window(path, topic, y0, y1, rows_per_period, records, today)
            stats[action] += 1
        except Exception as e:      # keep whatever the cache already has for this window
            stats["error"] += 1
            tqdm.write(f"  ❌ Error '{topic}' {y0}-{y1}: {e}")

        if records:
            df = pd.DataFrame(records)
            df["topic"] = topic
            frames.append(df)
        if action != cache.SKIP:
            sleep(cfg.REQUEST_DELAY)

    log.info(f"🗂️  Window: {stats[cache.SKIP]} dari cache, {stats[cache.DELTA]} update inkremental, "
          f"{stats[cache.FETCH]} diambil penuh, {stats['error']} gagal.")

    if not frames:
        log.warning("⚠️  Tidak ada data yang terkumpul.")
        return pd.DataFrame()

    df_all = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["bibcode"])
        .reset_index(drop=True)
    )
    years = pd.to_numeric(df_all["year"], errors="coerce")
    log.info(f"\n✅ Terkumpul {len(df_all)} paper unik dari {len(topics)} topik "
          f"(tahun {int(years.min())}-{int(years.max())}).")
    return df_all


def save_dataset(df: pd.DataFrame, path: Path = cfg.DATASET_PATH) -> Path:
    """Write the dataset CSV (parent folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    log.info(f"💾 Dataset disimpan: {path}  ({len(df)} baris)")
    return path


def load_dataset(path: Path = cfg.DATASET_PATH) -> pd.DataFrame:
    """Read the dataset CSV with every column as str."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} tidak ada. Jalankan dulu:  python main.py collect")
    # dtype=str keeps 'year' as "1999" (not 1999.0) and leaves bibcodes untouched
    return pd.read_csv(path, dtype=str, encoding="utf-8")


# ─────────────────────────────────────────────
# arXiv id resolution (needed for full text)
# ─────────────────────────────────────────────
_NEW_ARXIV = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
_OLD_ARXIV = re.compile(r"^([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$")
_ALT_BIBCODE_NEW = re.compile(r"^\d{4}arXiv(\d{4})(\d{4,5})[A-Z]$")      # 2016arXiv160203837A


def extract_arxiv_id(identifiers: list[str] | None, alt_bibcodes: list[str] | None = None) -> str:
    """Find an arXiv id in ADS `identifier` / `alternate_bibcode` values; "" if there is none.

    Handles "arXiv:1602.03837", bare "1602.03837", "arXiv:astro-ph/9805201" and the
    preprint bibcode form "2016arXiv160203837A".
    """
    for raw in identifiers or []:
        value = str(raw).strip()
        if value.lower().startswith("arxiv:"):
            value = value[6:]
        for pattern in (_NEW_ARXIV, _OLD_ARXIV):
            m = pattern.match(value)
            if m:
                return m.group(1)
    for raw in alt_bibcodes or []:
        m = _ALT_BIBCODE_NEW.match(str(raw).strip())
        if m:
            return f"{m.group(1)}.{m.group(2)}"
    return ""


def resolve_arxiv_ids(token: str, bibcodes: list[str], batch_size: int = cfg.ADS_ID_BATCH,
                      delay: float = cfg.REQUEST_DELAY) -> dict[str, str]:
    """Map bibcode -> arXiv id ("" when the paper has no preprint) with batched ADS queries.

    Papers missing from the ADS response are also mapped to "" so they are not queried again.
    """
    result: dict[str, str] = {}
    for start in tqdm(range(0, len(bibcodes), batch_size), desc="🔗 Resolve arXiv id", unit="batch"):
        batch = bibcodes[start:start + batch_size]
        query = "bibcode:(" + " OR ".join(f'"{b}"' for b in batch) + ")"
        try:
            docs = _fetch_identifiers(token, query, len(batch))
        except Exception as e:
            tqdm.write(f"  ❌ Gagal resolve batch {start}: {e}")
            continue
        for doc in docs:
            result[doc["bibcode"]] = extract_arxiv_id(doc.get("identifier"), doc.get("alternate_bibcode"))
        for b in batch:
            result.setdefault(b, "")
        time.sleep(delay)
    return result


def _fetch_identifiers(token: str, query: str, rows: int) -> list[dict]:
    """Query identifier fields; if ADS rejects `identifier` as a return field, retry without it."""
    for fl in ("bibcode,identifier,alternate_bibcode", "bibcode,alternate_bibcode"):
        try:
            return _ads_get(token, {"q": query, "fl": fl, "rows": rows}).get("response", {}).get("docs", [])
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 400 or fl == "bibcode,alternate_bibcode":
                raise
    return []
